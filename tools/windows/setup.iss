; 설치 파일을 만드는 설정(Inno Setup):  iscc /DVersion=1.0.0 tools\windows\setup.iss
[Setup]
AppId={{6E0B5C0E-9B0F-4C0B-9C55-7B2F6D3E41A7}
AppName=HandDesk
AppVersion={#Version}
AppPublisher=HandDesk
AppPublisherURL=https://github.com/Onbeom/HandDesk
DefaultDirName={autopf}\HandDesk
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
LicenseFile=..\..\LICENSE
SetupIconFile=..\..\build\handdesk.ico
UninstallDisplayIcon={app}\HandDesk.exe
OutputDir=..\..\dist
OutputBaseFilename=HandDesk-{#Version}-Setup
Compression=lzma2/fast
SolidCompression=yes
CloseApplications=yes

[Files]
Source: "..\..\dist\HandDesk\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autodesktop}\HandDesk"; Filename: "{app}\HandDesk.exe"
Name: "{autoprograms}\HandDesk\HandDesk"; Filename: "{app}\HandDesk.exe"
Name: "{autoprograms}\HandDesk\HandDesk (desktop)"; Filename: "{app}\HandDesk.exe"; Parameters: "--desktop"
Name: "{autoprograms}\HandDesk\HandDesk (off)"; Filename: "{app}\HandDesk.exe"; Parameters: "--off"

[UninstallRun]
Filename: "{app}\HandDesk.exe"; Parameters: "--off"; RunOnceId: "off"; Flags: runhidden
