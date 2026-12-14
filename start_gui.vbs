Option Explicit
Dim shell, fs, folder, python, quote
Set shell = CreateObject("WScript.Shell")
Set fs = CreateObject("Scripting.FileSystemObject")
folder = fs.GetParentFolderName(WScript.ScriptFullName)
python = fs.BuildPath(folder, ".venv\Scripts\pythonw.exe")
If Not fs.FileExists(python) Then
    MsgBox "Run Install-Windows.bat first.", vbExclamation, "Carpaccio Transcriber"
    WScript.Quit 1
End If
quote = Chr(34)
shell.CurrentDirectory = folder
shell.Run quote & python & quote & " " & quote & fs.BuildPath(folder, "gui.py") & quote, 0, False
