#!/usr/bin/env bash
# win_guest_bringup.sh — Unattended Windows Server 2022 Evaluation install + OpenSSH
# + NVIDIA R570 (572.83) WDDM vGPU bringup probe on kpg-epyc-01.
# Run ONLY on feat/windows-guest worktree / remote test host.
set -euo pipefail

WIN_DIR="/tmp/vgpu-rs-vm/win"
mkdir -p "$WIN_DIR/unattend"
cd "$WIN_DIR"

# 1. Create autounattend.xml for UEFI GPT install of Windows Server 2022 Standard Desktop Experience (index 2)
cat > "$WIN_DIR/unattend/autounattend.xml" <<'XML'
<?xml version="1.0" encoding="utf-8"?>
<unattend xmlns="urn:schemas-microsoft-com:unattend">
  <settings pass="windowsPE">
    <component name="Microsoft-Windows-International-Core-WinPE" processorArchitecture="amd64" publicKeyToken="31bf3856ad364e35" language="neutral" versionScope="nonSxS">
      <SetupUILanguage><UILanguage>en-US</UILanguage></SetupUILanguage>
      <InputLocale>en-US</InputLocale>
      <SystemLocale>en-US</SystemLocale>
      <UILanguage>en-US</UILanguage>
      <UserLocale>en-US</UserLocale>
    </component>
    <component name="Microsoft-Windows-Setup" processorArchitecture="amd64" publicKeyToken="31bf3856ad364e35" language="neutral" versionScope="nonSxS">
      <DiskConfiguration>
        <Disk wcm:action="add" xmlns:wcm="http://schemas.microsoft.com/WMIConfig/2002/State">
          <DiskID>0</DiskID>
          <WillWipeDisk>true</WillWipeDisk>
          <CreatePartitions>
            <CreatePartition wcm:action="add"><Order>1</Order><Type>EFI</Type><Size>260</Size></CreatePartition>
            <CreatePartition wcm:action="add"><Order>2</Order><Type>MSR</Type><Size>128</Size></CreatePartition>
            <CreatePartition wcm:action="add"><Order>3</Order><Type>Primary</Type><Extend>true</Extend></CreatePartition>
          </CreatePartitions>
          <ModifyPartitions>
            <ModifyPartition wcm:action="add"><Order>1</Order><PartitionID>1</PartitionID><Label>System</Label><Format>FAT32</Format></ModifyPartition>
            <ModifyPartition wcm:action="add"><Order>2</Order><PartitionID>3</PartitionID><Label>Windows</Label><Letter>C</Letter><Format>NTFS</Format></ModifyPartition>
          </ModifyPartitions>
        </Disk>
      </DiskConfiguration>
      <ImageInstall>
        <OSImage>
          <InstallFrom>
            <MetaData wcm:action="add" xmlns:wcm="http://schemas.microsoft.com/WMIConfig/2002/State">
              <Key>/IMAGE/INDEX</Key>
              <Value>2</Value>
            </MetaData>
          </InstallFrom>
          <InstallTo><DiskID>0</DiskID><PartitionID>3</PartitionID></InstallTo>
        </OSImage>
      </ImageInstall>
      <UserData>
        <AcceptEula>true</AcceptEula>
        <FullName>vGPU Test</FullName>
        <Organization>open-iov</Organization>
      </UserData>
    </component>
  </settings>
  <settings pass="specialize">
    <component name="Microsoft-Windows-Shell-Setup" processorArchitecture="amd64" publicKeyToken="31bf3856ad364e35" language="neutral" versionScope="nonSxS">
      <ComputerName>VGPU-WIN22</ComputerName>
      <TimeZone>UTC</TimeZone>
    </component>
    <component name="Microsoft-Windows-TerminalServices-LocalSessionManager" processorArchitecture="amd64" publicKeyToken="31bf3856ad364e35" language="neutral" versionScope="nonSxS">
      <fDenyTSConnections>false</fDenyTSConnections>
    </component>
  </settings>
  <settings pass="oobeSystem">
    <component name="Microsoft-Windows-Shell-Setup" processorArchitecture="amd64" publicKeyToken="31bf3856ad364e35" language="neutral" versionScope="nonSxS">
      <OOBE>
        <HideEULAPage>true</HideEULAPage>
        <HideWirelessSetupInOOBE>true</HideWirelessSetupInOOBE>
        <NetworkLocation>Work</NetworkLocation>
        <ProtectYourPC>3</ProtectYourPC>
      </OOBE>
      <UserAccounts>
        <AdministratorPassword>
          <Value>VgpuWin2026!</Value>
          <PlainText>true</PlainText>
        </AdministratorPassword>
      </UserAccounts>
      <AutoLogon>
        <Password><Value>VgpuWin2026!</Value><PlainText>true</PlainText></Password>
        <Enabled>true</Enabled>
        <LogonCount>5</LogonCount>
        <Username>Administrator</Username>
      </AutoLogon>
      <FirstLogonCommands>
        <SynchronousCommand wcm:action="add" xmlns:wcm="http://schemas.microsoft.com/WMIConfig/2002/State">
          <Order>1</Order>
          <Description>Configure OpenSSH Server and WinRM</Description>
          <CommandLine>powershell -NoProfile -ExecutionPolicy Bypass -File E:\bootstrap.ps1</CommandLine>
        </SynchronousCommand>
        <SynchronousCommand wcm:action="add" xmlns:wcm="http://schemas.microsoft.com/WMIConfig/2002/State">
          <Order>2</Order>
          <Description>Fallback F drive bootstrap</Description>
          <CommandLine>powershell -NoProfile -ExecutionPolicy Bypass -File F:\bootstrap.ps1</CommandLine>
        </SynchronousCommand>
      </FirstLogonCommands>
    </component>
  </settings>
</unattend>
XML

# Embed SSH public key so we can SSH passwordlessly into Windows Administrator!
PUBKEY=$(cat /tmp/vgpu-rs-vm/id_ed25519.pub)
cat > "$WIN_DIR/unattend/bootstrap.ps1" <<PS1
Start-Transcript -Path C:\bootstrap.log -Append
try {
    # Disable firewall on private/public for lab SSH
    netsh advfirewall set allprofiles state off
    # Install OpenSSH Server capability (offline or online)
    Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0 -ErrorAction SilentlyContinue
    Start-Service sshd -ErrorAction SilentlyContinue
    Set-Service -Name sshd -StartupType Automatic -ErrorAction SilentlyContinue
    # Configure authorized_keys for Administrator
    \$sshDir = "C:\ProgramData\ssh"
    New-Item -ItemType Directory -Force -Path \$sshDir | Out-Null
    Set-Content -Path "\$sshDir\administrators_authorized_keys" -Value "$PUBKEY" -Encoding Ascii
    icacls "\$sshDir\administrators_authorized_keys" /inheritance:r /grant "Administrators:F" /grant "SYSTEM:F"
    # Restart sshd to ensure key auth picks up
    Restart-Service sshd -ErrorAction SilentlyContinue
    # Set default shell to PowerShell or cmd
    New-ItemProperty -Path "HKLM:\SOFTWARE\OpenSSH" -Name DefaultShell -Value "C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe" -PropertyType String -Force -ErrorAction SilentlyContinue
    "BOOTSTRAP_DONE" | Out-File C:\bootstrap_done.txt
} catch {
    \$_ | Out-File C:\bootstrap_err.txt
}
Stop-Transcript
PS1

genisoimage -quiet -J -r -V UNATTEND -o "$WIN_DIR/unattend.iso" "$WIN_DIR/unattend"
rm -f "$WIN_DIR/win2022.qcow2" "$WIN_DIR/OVMF_VARS.fd" "$WIN_DIR/win.pid" "$WIN_DIR/mon.sock"
qemu-img create -f qcow2 "$WIN_DIR/win2022.qcow2" 40G
cp /usr/share/pve-edk2-firmware/OVMF_VARS_4M.fd "$WIN_DIR/OVMF_VARS.fd"

qemu-system-x86_64 \
  -name vgpu-rs-win2022 \
  -enable-kvm -machine q35,accel=kvm \
  -cpu host,kvm=off,hv_relaxed,hv_spinlocks=0x1fff,hv_vapic,hv_time,hv_vendor_id=1234567890ab \
  -smp 8 -m 8192 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/pve-edk2-firmware/OVMF_CODE_4M.fd \
  -drive if=pflash,format=raw,file="$WIN_DIR/OVMF_VARS.fd" \
  -device ich9-ahci,id=ahci \
  -drive id=disk0,file="$WIN_DIR/win2022.qcow2",if=none,format=qcow2,cache=unsafe \
  -device ide-hd,drive=disk0,bus=ahci.0 \
  -drive id=cd0,file="$WIN_DIR/win2022.iso",media=cdrom,if=none \
  -device ide-cd,drive=cd0,bus=ahci.1 \
  -drive id=cd1,file="$WIN_DIR/unattend.iso",media=cdrom,if=none \
  -device ide-cd,drive=cd1,bus=ahci.2 \
  -netdev user,id=net0,hostfwd=tcp:127.0.0.1:2295-:22 \
  -device e1000e,netdev=net0 \
  -vga std -vnc 127.0.0.1:95 \
  -monitor unix:"$WIN_DIR/mon.sock",server,nowait \
  -pidfile "$WIN_DIR/win.pid" \
  -daemonize

echo "Windows Server 2022 VM started (PID=$(cat $WIN_DIR/win.pid), VNC :95, SSH 2295)"
# Press key to boot UEFI CD prompt ("Press any key to boot from CD or DVD...")
sleep 2
for k in 1 2 3 4 5; do
  python3 -c '
import socket, time
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect("/tmp/vgpu-rs-vm/win/mon.sock")
s.sendall(b"sendkey ret\n")
time.sleep(0.2)
s.close()
'
  sleep 1
done
echo "Sent boot keystrokes; waiting for unattended Windows Setup + OpenSSH on 127.0.0.1:2295..."
for i in $(seq 1 90); do
  if ssh -n -i /tmp/vgpu-rs-vm/id_ed25519 -o StrictHostKeyChecking=no -o ConnectTimeout=3 -o BatchMode=yes -p 2295 Administrator@127.0.0.1 'echo WIN_SSH_READY' 2>/dev/null; then
    echo "WINDOWS SERVER 2022 INSTALL + OPENSSH READY after $((i*10))s!"
    exit 0
  fi
  if [ $((i % 6)) -eq 0 ]; then
    echo "  ...installing ($((i*10))s elapsed, disk=$(du -sh $WIN_DIR/win2022.qcow2 | awk '{print $1}'))"
  fi
  sleep 10
done
echo "TIMED OUT waiting for SSH on 2295 (disk=$(du -sh $WIN_DIR/win2022.qcow2 | awk '{print $1}'))"
exit 1
