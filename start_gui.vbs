' start_gui.vbs — Запуск Carpaccio Transcriber без консоли
' Двойной клик по этому файлу откроет GUI напрямую

Set WshShell = CreateObject("WScript.Shell")
Set FSO = CreateObject("Scripting.FileSystemObject")
scriptDir = FSO.GetParentFolderName(WScript.ScriptFullName)

pythonPath = scriptDir & "\.venv\Scripts\pythonw.exe"
ffmpegDir = ""

' Find ffmpeg
Set folder = FSO.GetFolder(scriptDir & "\bin")
RecursiveSearch folder

Function RecursiveSearch(folder)
    For Each file In folder.Files
        If LCase(file.Name) = "ffmpeg.exe" Then
            ffmpegDir = FSO.GetParentFolderName(file.Path)
            Exit Function
        End If
    Next
    For Each subFolder In folder.SubFolders
        RecursiveSearch subFolder
        If ffmpegDir <> "" Then Exit Function
    Next
End Function

' Build command
envPath = "%PATH%"
If ffmpegDir <> "" Then
    envPath = ffmpegDir & ";" & envPath
End If

cmd = "cmd /c ""set PATH=" & envPath & " && " & pythonPath & " """ & scriptDir & "\gui.py"""""

WshShell.Run cmd, 0, False
