[Setup]
AppName=Carpaccio Transcriber
AppVersion=1.6.2
AppId=CarpaccioTranscriber.Desktop
DefaultDirName={localappdata}\Programs\CarpaccioTranscriber
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
DisableDirPage=yes
DisableProgramGroupPage=yes
UsePreviousAppDir=no
SetupIconFile=assets\icon.ico
UninstallDisplayIcon={app}\assets\icon.ico
WizardStyle=modern
OutputDir=dist
OutputBaseFilename=Carpaccio-Transcriber-1.6.2-Windows-x64
Compression=lzma2
SolidCompression=yes
#ifdef SmokeTest
Uninstallable=no
CreateUninstallRegKey=no
#endif

[Languages]
Name: "ru"; MessagesFile: "compiler:Languages\Russian.isl"

[Files]
Source: "setup.ps1"; Flags: dontcopy
Source: "check_install.py"; Flags: dontcopy
Source: "requirements-windows.txt"; Flags: dontcopy
Source: "constraints-windows.txt"; Flags: dontcopy
Source: "transcribe_gigaam.py"; Flags: dontcopy
Source: "transcriber_runtime.py"; Flags: dontcopy
Source: "gui.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "transcribe_gigaam.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "transcriber_runtime.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "transcribe_whisper.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "api_transcribe.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "assets\icon.ico"; DestDir: "{app}\assets"
Source: "assets\icon-v2.ico"; DestDir: "{app}\assets"
Source: "assets\icon.png"; DestDir: "{app}\assets"
Source: "LICENSE"; DestDir: "{app}"
Source: "ИНСТРУКЦИЯ.md"; DestDir: "{app}"
Source: "CLOUD.md"; DestDir: "{app}"

#ifndef SmokeTest
[Icons]
Name: "{userprograms}\Carpaccio Transcriber"; Filename: "{app}\runtime-core\env\Scripts\pythonw.exe"; Parameters: """{app}\gui.py"""; WorkingDir: "{app}"; IconFilename: "{app}\assets\icon.ico"
Name: "{userdesktop}\Carpaccio Transcriber"; Filename: "{app}\runtime-core\env\Scripts\pythonw.exe"; Parameters: """{app}\gui.py"""; WorkingDir: "{app}"; IconFilename: "{app}\assets\icon.ico"; Check: NoExistingShortcut

[Run]
Filename: "{app}\runtime-core\env\Scripts\pythonw.exe"; Parameters: """{app}\gui.py"""; WorkingDir: "{app}"; Description: "Открыть Carpaccio Transcriber"; Flags: postinstall nowait skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\runtime-core"
Type: filesandordirs; Name: "{app}\__pycache__"
Type: files; Name: "{app}\models\gigaam\v3_e2e_rnnt.ckpt"
Type: files; Name: "{app}\models\gigaam\v3_e2e_rnnt_tokenizer.model"
Type: dirifempty; Name: "{app}\models\gigaam"
Type: dirifempty; Name: "{app}\models"
#endif

[Code]
var
  Device: TInputOptionWizardPage;
  Progress: TOutputProgressWizardPage;

function NoExistingShortcut: Boolean;
begin
  Result := not FileExists(ExpandConstant('{userdesktop}\Carpaccio Transcriber.lnk'));
end;

procedure InitializeWizard;
begin
  Device := CreateInputOptionPage(wpWelcome, 'Как обрабатывать записи?',
    'Для русского языка установится GigaAM v3. Записи обрабатываются на компьютере.',
    'Для установки нужен интернет. Загрузка может занять несколько минут. Если сомневаетесь, оставьте первый вариант.', True, False);
  Device.Add('На процессоре — без видеокарты, загрузка около 1 ГБ');
  Device.Add('С ускорением NVIDIA — загрузка около 3,5 ГБ');
  Device.SelectedValueIndex := 0;
  Progress := CreateOutputProgressPage('Подготовка приложения',
    'Скачиваем и проверяем компоненты. Не закрывайте окно.');
end;

procedure UpdateStep(const S: String; const Error, FirstLine: Boolean);
var
  Step: Integer;
  Caption: String;
begin
  Log(S);
  if Copy(S, 3, 3) <> '/5]' then Exit;
  Step := StrToIntDef(Copy(S, 2, 1), 0);
  case Step of
    1: Caption := 'Готовим Python';
    2: Caption := 'Скачиваем движок распознавания';
    3: Caption := 'Устанавливаем поддержку аудио и видео';
    4: Caption := 'Загружаем русскую модель GigaAM (449 МБ)';
    5: Caption := 'Проверяем запуск и модель';
  else Exit;
  end;
  Progress.SetText(Caption, Format('Шаг %d из 5', [Step]));
  Progress.SetProgress(Step, 6);
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Mode, Params: String;
  Code: Integer;
begin
  Result := '';
  if not FileExists(ExpandConstant('{sys}\msvcp140.dll')) or
     not FileExists(ExpandConstant('{sys}\vcruntime140_1.dll')) then begin
    Result := 'Установите Microsoft Visual C++ x64 и повторите установку. Ссылка https://aka.ms/vs/17/release/vc_redist.x64.exe';
    if not WizardSilent then
      if MsgBox('На компьютере нет библиотек Microsoft Visual C++. Открыть загрузку с сайта Microsoft?', mbConfirmation, MB_YESNO) = IDYES then
        ShellExec('open', 'https://aka.ms/vs/17/release/vc_redist.x64.exe', '', '', SW_SHOWNORMAL, ewNoWait, Code);
    Exit;
  end;
  Mode := 'cpu';
  if Device.SelectedValueIndex = 1 then Mode := 'nvidia';
  Progress.Show;
  try
    Progress.SetText('Подготовка установки', '');
    ExtractTemporaryFile('setup.ps1');
    ExtractTemporaryFile('requirements-windows.txt');
    ExtractTemporaryFile('constraints-windows.txt');
    ExtractTemporaryFile('check_install.py');
    ExtractTemporaryFile('transcribe_gigaam.py');
    ExtractTemporaryFile('transcriber_runtime.py');
    Params := ExpandConstant('-NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "{tmp}\setup.ps1" -Installer -InstallRoot "{app}" -Device ') + Mode;
    if not ExecAndLogOutput(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'), Params,
      ExpandConstant('{tmp}'), SW_HIDE, ewWaitUntilTerminated, Code, @UpdateStep) or (Code <> 0) then
      Result := 'Установка не завершена. Проверьте подключение к интернету и свободное место. Повторите попытку. Журнал находится в %TEMP%\Carpaccio-setup.log';
  finally
    Progress.Hide;
  end;
end;
