// SPDX-License-Identifier: GPL-2.0
/*
 * mdev_compat.c - Minimal in-module Linux mdev bus compatibility layer for
 * host kernels built with CONFIG_VFIO=m but without CONFIG_VFIO_MDEV
 * (e.g., Ubuntu 7.0.0-1019-nvidia on aarch64 DGX Spark).
 *
 * Compiles to an empty translation unit when CONFIG_VFIO_MDEV is enabled so
 * standard x86_64 hosts use the kernel's native mdev.ko unchanged.
 */

#include <linux/kconfig.h>

#if !IS_ENABLED(CONFIG_VFIO_MDEV)

#include <linux/atomic.h>
#include <linux/device.h>
#include <linux/errno.h>
#include <linux/kobject.h>
#include <linux/list.h>
#include <linux/mdev.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/rwsem.h>
#include <linux/slab.h>
#include <linux/string.h>
#include <linux/sysfs.h>
#include <linux/uuid.h>
#include <linux/version.h>

#include "mdev_compat.h"

struct vgpu_mdev_type_attr {
	struct attribute attr;
	ssize_t (*show)(struct mdev_type *mtype, char *buf);
	ssize_t (*store)(struct mdev_type *mtype, const char *buf, size_t count);
};

#define VGPU_MDEV_TYPE_ATTR_RO(_name) \
	static struct vgpu_mdev_type_attr vgpu_mdev_type_attr_##_name = { \
		.attr = { .name = __stringify(_name), .mode = 0444 }, \
		.show = _name##_show, \
	}

#define VGPU_MDEV_TYPE_ATTR_WO(_name) \
	static struct vgpu_mdev_type_attr vgpu_mdev_type_attr_##_name = { \
		.attr = { .name = __stringify(_name), .mode = 0200 }, \
		.store = _name##_store, \
	}

static DEFINE_MUTEX(vgpu_mdev_list_lock);
static LIST_HEAD(vgpu_mdev_list);
static bool vgpu_mdev_bus_registered;

static int vgpu_mdev_match(struct device *dev,
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 11, 0)
			   const struct device_driver *drv)
#else
			   struct device_driver *drv)
#endif
{
	struct mdev_device *mdev = to_mdev_device(dev);
	struct mdev_driver *mdrv =
		container_of(drv, struct mdev_driver, driver);

	return mdev->type && mdev->type->parent &&
	       mdev->type->parent->mdev_driver == mdrv;
}

static int vgpu_mdev_probe(struct device *dev)
{
	struct mdev_device *mdev = to_mdev_device(dev);
	struct mdev_driver *drv = mdev->type->parent->mdev_driver;

	if (!drv || !drv->probe)
		return 0;
	return drv->probe(mdev);
}

static void vgpu_mdev_remove(struct device *dev)
{
	struct mdev_device *mdev = to_mdev_device(dev);
	struct mdev_driver *drv = mdev->type->parent->mdev_driver;

	if (drv && drv->remove)
		drv->remove(mdev);
}

static void vgpu_mdev_device_remove_common(struct mdev_device *mdev)
{
	struct mdev_type *type = mdev->type;

	sysfs_remove_link(&mdev->dev.kobj, "mdev_type");
	if (type && type->devices_kobj)
		sysfs_remove_link(type->devices_kobj, dev_name(&mdev->dev));
	device_unregister(&mdev->dev);
}

static ssize_t remove_store(struct device *dev, struct device_attribute *attr,
			    const char *buf, size_t count)
{
	struct mdev_device *mdev = to_mdev_device(dev);
	struct mdev_parent *parent;
	unsigned long val;

	if (kstrtoul(buf, 0, &val) < 0)
		return -EINVAL;
	if (!val)
		return count;

	mutex_lock(&vgpu_mdev_list_lock);
	if (!mdev->active) {
		mutex_unlock(&vgpu_mdev_list_lock);
		return -EAGAIN;
	}
	parent = mdev->type ? mdev->type->parent : NULL;
	if (!parent || !down_read_trylock(&parent->unreg_sem)) {
		mutex_unlock(&vgpu_mdev_list_lock);
		return -EBUSY;
	}
	if (!parent->dev) {
		up_read(&parent->unreg_sem);
		mutex_unlock(&vgpu_mdev_list_lock);
		return -ENODEV;
	}
	mdev->active = false;
	list_del(&mdev->next);
	mutex_unlock(&vgpu_mdev_list_lock);

	device_remove_file_self(dev, attr);
	vgpu_mdev_device_remove_common(mdev);
	up_read(&parent->unreg_sem);

	return count;
}
static DEVICE_ATTR_WO(remove);

static struct attribute *vgpu_mdev_dev_attrs[] = {
	&dev_attr_remove.attr,
	NULL,
};

static const struct attribute_group vgpu_mdev_dev_group = {
	.attrs = vgpu_mdev_dev_attrs,
};

static const struct attribute_group *vgpu_mdev_dev_groups[] = {
	&vgpu_mdev_dev_group,
	NULL,
};

static struct bus_type vgpu_mdev_bus_type = {
	.name = "mdev",
	.match = vgpu_mdev_match,
	.probe = vgpu_mdev_probe,
	.remove = vgpu_mdev_remove,
	.dev_groups = vgpu_mdev_dev_groups,
};

static void vgpu_mdev_device_release(struct device *dev)
{
	struct mdev_device *mdev = to_mdev_device(dev);

	kfree(mdev);
}

static ssize_t name_show(struct mdev_type *mtype, char *buf)
{
	return sysfs_emit(buf, "%s\n",
			  mtype->pretty_name ? mtype->pretty_name :
			  (mtype->sysfs_name ? mtype->sysfs_name : ""));
}
VGPU_MDEV_TYPE_ATTR_RO(name);

static ssize_t description_show(struct mdev_type *mtype, char *buf)
{
	struct mdev_driver *drv = mtype->parent ? mtype->parent->mdev_driver : NULL;

	if (drv && drv->show_description)
		return drv->show_description(mtype, buf);
	return sysfs_emit(buf, "%s\n",
			  mtype->pretty_name ? mtype->pretty_name : "");
}
VGPU_MDEV_TYPE_ATTR_RO(description);

static ssize_t device_api_show(struct mdev_type *mtype, char *buf)
{
	struct mdev_driver *drv = mtype->parent ? mtype->parent->mdev_driver : NULL;

	return sysfs_emit(buf, "%s\n",
			  (drv && drv->device_api) ? drv->device_api : "vfio-pci");
}
VGPU_MDEV_TYPE_ATTR_RO(device_api);

static ssize_t available_instances_show(struct mdev_type *mtype, char *buf)
{
	struct mdev_driver *drv = mtype->parent ? mtype->parent->mdev_driver : NULL;
	unsigned int avail = 1;

	if (drv && drv->get_available)
		avail = drv->get_available(mtype);
	else if (mtype->parent)
		avail = atomic_read(&mtype->parent->available_instances);
	return sysfs_emit(buf, "%u\n", avail);
}
VGPU_MDEV_TYPE_ATTR_RO(available_instances);

static ssize_t create_store(struct mdev_type *mtype, const char *buf,
			    size_t count)
{
	struct mdev_parent *parent = mtype->parent;
	struct mdev_device *mdev, *pos;
	guid_t uuid;
	char uuid_str[UUID_STRING_LEN + 1];
	int ret;

	if (!parent)
		return -ENODEV;

	if (count < UUID_STRING_LEN)
		return -EINVAL;
	memcpy(uuid_str, buf, UUID_STRING_LEN);
	uuid_str[UUID_STRING_LEN] = '\0';
	if (guid_parse(uuid_str, &uuid))
		return -EINVAL;

	/* Use trylock to avoid AB-BA deadlock with mdev_unregister_parent()
	 * removing the type kobject while holding down_write(&unreg_sem). */
	if (!down_read_trylock(&parent->unreg_sem))
		return -ENODEV;
	if (!parent->dev) {
		up_read(&parent->unreg_sem);
		return -ENODEV;
	}

	mutex_lock(&vgpu_mdev_list_lock);
	if (parent->mdev_driver && parent->mdev_driver->get_available &&
	    parent->mdev_driver->get_available(mtype) == 0) {
		mutex_unlock(&vgpu_mdev_list_lock);
		up_read(&parent->unreg_sem);
		return -ENOSPC;
	}
	list_for_each_entry(pos, &vgpu_mdev_list, next) {
		if (guid_equal(&pos->uuid, &uuid)) {
			mutex_unlock(&vgpu_mdev_list_lock);
			up_read(&parent->unreg_sem);
			return -EEXIST;
		}
	}

	mdev = kzalloc(sizeof(*mdev), GFP_KERNEL);
	if (!mdev) {
		mutex_unlock(&vgpu_mdev_list_lock);
		up_read(&parent->unreg_sem);
		return -ENOMEM;
	}

	guid_copy(&mdev->uuid, &uuid);
	mdev->type = mtype;
	/* Keep active=false until device_add + driver bind + symlinks complete
	 * so concurrent remove_store() cannot tear down a half-created mdev. */
	mdev->active = false;
	device_initialize(&mdev->dev);
	mdev->dev.parent = parent->dev;
	mdev->dev.bus = &vgpu_mdev_bus_type;
	mdev->dev.release = vgpu_mdev_device_release;
	dev_set_name(&mdev->dev, "%pUl", &mdev->uuid);
	get_device(&mdev->dev);
	list_add(&mdev->next, &vgpu_mdev_list);
	mutex_unlock(&vgpu_mdev_list_lock);

	ret = device_add(&mdev->dev);
	if (ret) {
		mutex_lock(&vgpu_mdev_list_lock);
		list_del(&mdev->next);
		mutex_unlock(&vgpu_mdev_list_lock);
		put_device(&mdev->dev);
		put_device(&mdev->dev);
		up_read(&parent->unreg_sem);
		return ret;
	}
	if (!mdev->dev.driver) {
		device_del(&mdev->dev);
		mutex_lock(&vgpu_mdev_list_lock);
		list_del(&mdev->next);
		mutex_unlock(&vgpu_mdev_list_lock);
		put_device(&mdev->dev);
		put_device(&mdev->dev);
		up_read(&parent->unreg_sem);
		return -ENOSPC;
	}

	if (mtype->devices_kobj) {
		ret = sysfs_create_link(mtype->devices_kobj, &mdev->dev.kobj,
					dev_name(&mdev->dev));
		if (ret)
			pr_warn("vgpu_rs-mdev: symlink devices/%s failed: %d\n",
				dev_name(&mdev->dev), ret);
	}
	ret = sysfs_create_link(&mdev->dev.kobj, &mtype->kobj, "mdev_type");
	if (ret)
		pr_warn("vgpu_rs-mdev: symlink mdev_type failed: %d\n", ret);

	mutex_lock(&vgpu_mdev_list_lock);
	mdev->active = true;
	mutex_unlock(&vgpu_mdev_list_lock);

	put_device(&mdev->dev);
	up_read(&parent->unreg_sem);
	return count;
}
VGPU_MDEV_TYPE_ATTR_WO(create);

static struct attribute *vgpu_mdev_type_attrs[] = {
	&vgpu_mdev_type_attr_create.attr,
	&vgpu_mdev_type_attr_name.attr,
	&vgpu_mdev_type_attr_description.attr,
	&vgpu_mdev_type_attr_device_api.attr,
	&vgpu_mdev_type_attr_available_instances.attr,
	NULL,
};
ATTRIBUTE_GROUPS(vgpu_mdev_type);

static ssize_t vgpu_mdev_type_attr_show(struct kobject *kobj,
					struct attribute *attr, char *buf)
{
	struct mdev_type *mtype = container_of(kobj, struct mdev_type, kobj);
	struct vgpu_mdev_type_attr *mattr =
		container_of(attr, struct vgpu_mdev_type_attr, attr);

	if (!mattr->show)
		return -EIO;
	return mattr->show(mtype, buf);
}

static ssize_t vgpu_mdev_type_attr_store(struct kobject *kobj,
					 struct attribute *attr,
					 const char *buf, size_t count)
{
	struct mdev_type *mtype = container_of(kobj, struct mdev_type, kobj);
	struct vgpu_mdev_type_attr *mattr =
		container_of(attr, struct vgpu_mdev_type_attr, attr);

	if (!mattr->store)
		return -EIO;
	return mattr->store(mtype, buf, count);
}

static const struct sysfs_ops vgpu_mdev_type_sysfs_ops = {
	.show = vgpu_mdev_type_attr_show,
	.store = vgpu_mdev_type_attr_store,
};

static void vgpu_mdev_type_release(struct kobject *kobj)
{
	/* Lifetime of struct mdev_type is managed by the caller. */
}

static const struct kobj_type vgpu_mdev_type_ktype = {
	.sysfs_ops = &vgpu_mdev_type_sysfs_ops,
	.default_groups = vgpu_mdev_type_groups,
	.release = vgpu_mdev_type_release,
};

int mdev_register_driver(struct mdev_driver *drv)
{
	if (!drv)
		return -EINVAL;
	drv->driver.bus = &vgpu_mdev_bus_type;
	return driver_register(&drv->driver);
}

void mdev_unregister_driver(struct mdev_driver *drv)
{
	if (!drv)
		return;
	driver_unregister(&drv->driver);
}

int mdev_register_parent(struct mdev_parent *parent, struct device *dev,
			 struct mdev_driver *mdev_driver,
			 struct mdev_type **types, unsigned int nr_types)
{
	const char *drv_name;
	unsigned int i;
	int ret;

	if (!parent || !dev || !mdev_driver)
		return -EINVAL;

	/* Keep parent->dev = NULL until every type and its devices dir is registered
	 * so create_store() fails closed during partial registration / unwind. */
	parent->dev = NULL;
	parent->mdev_driver = mdev_driver;
	parent->types = types;
	parent->nr_types = nr_types;
	init_rwsem(&parent->unreg_sem);
	atomic_set(&parent->available_instances,
		   mdev_driver->max_instances ? mdev_driver->max_instances : 16);

	parent->mdev_types_kset = kset_create_and_add("mdev_supported_types",
						      NULL, &dev->kobj);
	if (!parent->mdev_types_kset)
		return -ENOMEM;

	drv_name = dev_driver_string(dev);
	if (!drv_name || !drv_name[0])
		drv_name = "vgpu_rs";

	for (i = 0; i < nr_types; i++) {
		struct mdev_type *t = types[i];

		if (!t || !t->sysfs_name)
			continue;
		t->parent = parent;
		t->kobj.kset = parent->mdev_types_kset;
		ret = kobject_init_and_add(&t->kobj, &vgpu_mdev_type_ktype,
					   NULL, "%s-%s", drv_name,
					   t->sysfs_name);
		if (ret)
			goto err_unwind;
		t->devices_kobj = kobject_create_and_add("devices", &t->kobj);
		if (!t->devices_kobj) {
			kobject_put(&t->kobj);
			ret = -ENOMEM;
			goto err_unwind;
		}
	}

	down_write(&parent->unreg_sem);
	parent->dev = dev;
	up_write(&parent->unreg_sem);
	return 0;

err_unwind:
	while (i-- > 0) {
		struct mdev_type *t = types[i];

		if (!t)
			continue;
		if (t->devices_kobj) {
			kobject_put(t->devices_kobj);
			t->devices_kobj = NULL;
		}
		kobject_put(&t->kobj);
		t->parent = NULL;
	}
	kset_unregister(parent->mdev_types_kset);
	parent->mdev_types_kset = NULL;
	return ret;
}

void mdev_unregister_parent(struct mdev_parent *parent)
{
	struct mdev_device *mdev, *tmp;
	LIST_HEAD(to_remove);
	unsigned int i;

	if (!parent)
		return;

	down_write(&parent->unreg_sem);
	/* Mark parent unregistered under write lock so any subsequent create/remove
	 * trylock fails closed even after unreg_sem is released for kobject removal. */
	parent->dev = NULL;

	mutex_lock(&vgpu_mdev_list_lock);
	list_for_each_entry_safe(mdev, tmp, &vgpu_mdev_list, next) {
		if (mdev->type && mdev->type->parent == parent && mdev->active) {
			mdev->active = false;
			list_move_tail(&mdev->next, &to_remove);
		}
	}
	mutex_unlock(&vgpu_mdev_list_lock);

	list_for_each_entry_safe(mdev, tmp, &to_remove, next) {
		list_del(&mdev->next);
		vgpu_mdev_device_remove_common(mdev);
	}

	/* Drop unreg_sem BEFORE removing sysfs kobjects so any concurrent sysfs
	 * callback holding kernfs kn->active drains cleanly without AB-BA deadlock. */
	up_write(&parent->unreg_sem);

	for (i = 0; i < parent->nr_types; i++) {
		struct mdev_type *t = parent->types ? parent->types[i] : NULL;

		if (!t)
			continue;
		if (t->devices_kobj) {
			kobject_put(t->devices_kobj);
			t->devices_kobj = NULL;
		}
		kobject_put(&t->kobj);
		t->parent = NULL;
	}

	if (parent->mdev_types_kset) {
		kset_unregister(parent->mdev_types_kset);
		parent->mdev_types_kset = NULL;
	}
}

int vgpu_rs_mdev_compat_init(void)
{
	int ret;

	if (vgpu_mdev_bus_registered)
		return 0;
	ret = bus_register(&vgpu_mdev_bus_type);
	if (ret) {
		pr_err("vgpu_rs-mdev: bus_register failed: %d\n", ret);
		return ret;
	}
	vgpu_mdev_bus_registered = true;
	pr_info("vgpu_rs-mdev: registered in-module mdev bus compat layer (CONFIG_VFIO_MDEV unset)\n");
	return 0;
}

void vgpu_rs_mdev_compat_exit(void)
{
	if (!vgpu_mdev_bus_registered)
		return;
	bus_unregister(&vgpu_mdev_bus_type);
	vgpu_mdev_bus_registered = false;
}

#endif /* !IS_ENABLED(CONFIG_VFIO_MDEV) */
