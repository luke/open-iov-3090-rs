# Out-of-tree Linux kernel module build for open-iov-lab-rs (Proxmox 7.0 x86_64).
KDIR ?= /lib/modules/$(shell uname -r)/build
RUSTFLAGS_KMOD := -Crelocation-model=static -Ccode-model=kernel \
	-Zretpoline-external-thunk -Zfunction-return-thunk-extern \
	-Cforce-frame-pointers=yes -Cpanic=abort -Cdebuginfo=0 -Zplt=yes

A := ../target/x86_64-unknown-none/release/libvgpu_staticlib.a

SYMS := \
	vgpu_range_ok vgpu_slice_ok vgpu_window_in_host_va_hole \
	vgpu_vid_leaf_in_slice vgpu_vid_leaf_build vgpu_sanitize_kind \
	vgpu_ce_guard_init vgpu_ce_guard_step vgpu_phys_ce_plan \
	vgpu_allowlist_decide vgpu_boot_init vgpu_boot_state \
	vgpu_boot_check_clean vgpu_boot_wpr_layout vgpu_boot_fwsec_frts \
	vgpu_boot_preboot_rpcs vgpu_boot_booter_load \
	vgpu_boot_wait_init_done vgpu_boot_teardown

rust-obj:
	cd .. && RUSTFLAGS="$(RUSTFLAGS_KMOD)" cargo +nightly build --release \
		-p vgpu-staticlib --no-default-features --features panic-never \
		--target x86_64-unknown-none -Zbuild-std=core
	ld -r --gc-sections $(addprefix -u ,$(SYMS)) --whole-archive $(A) -o vgpu_rs_rust.o_shipped
	objcopy --remove-section=.llvmbc --remove-section=.llvmcmd \
		$(addprefix --keep-global-symbol=,$(SYMS)) vgpu_rs_rust.o_shipped
	echo 'cmd_$(CURDIR)/vgpu_rs_rust.o := cp vgpu_rs_rust.o_shipped vgpu_rs_rust.o' > .vgpu_rs_rust.o.cmd
	@echo "=== undefined symbols required by Rust staticlib ==="
	nm -u vgpu_rs_rust.o_shipped

modules:
	$(MAKE) -C $(KDIR) M=$(CURDIR) modules

clean:
	$(MAKE) -C $(KDIR) M=$(CURDIR) clean
	rm -f vgpu_rs_rust.o_shipped .vgpu_rs_rust.o.cmd

.PHONY: rust-obj modules clean
