#ifndef AppBundle
  #error Specify the absolute PyInstaller bundle directory with /DAppBundle=...
#endif
#ifndef InstallerOutput
  #error Specify the absolute installer output directory with /DInstallerOutput=...
#endif
#ifndef InstallerVersion
  #define InstallerVersion "1.0.0"
#endif

#define AppName "SEG-D Imager"
#define AppExe "SEG-D-Imager.exe"
#define BundleDir AddBackslash(AppBundle)
#if !FileExists(BundleDir + AppExe)
  #error The application executable is missing from AppBundle.
#endif
#if !FileExists(BundleDir + "release-manifest.json")
  #error The release manifest is missing from AppBundle.
#endif

[Setup]
; Keep the same AppId for future upgrades. Inno records only the installed files.
AppId={{F90CACF6-A406-4FDC-91D6-319A38925C27}
AppName={#AppName}
AppVersion={#InstallerVersion}
AppPublisher={#AppName}
DefaultDirName={localappdata}\Programs\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
AllowNoIcons=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64os
ArchitecturesInstallIn64BitMode=x64os
MinVersion=10.0
UninstallDisplayIcon={app}\{#AppExe}
CloseApplications=yes
RestartApplications=no
WizardStyle=modern
Compression=lzma2
SolidCompression=yes
VersionInfoVersion={#InstallerVersion}
VersionInfoDescription={#AppName} Kurulum Programı
OutputDir={#InstallerOutput}
OutputBaseFilename=SEG-D-Imager-Setup-v{#InstallerVersion}-win64

[Languages]
Name: "turkish"; MessagesFile: "compiler:Languages\Turkish.isl"

[Tasks]
Name: "desktopicon"; Description: "Masaüstü kısayolu oluştur"; Flags: unchecked

[Files]
Source: "{#BundleDir}*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "SETUP_KULLANIM.txt"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"; Check: not WizardNoIcons
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "SEG-D Imager uygulamasını aç"; WorkingDir: "{app}"; Flags: postinstall nowait skipifsilent unchecked
