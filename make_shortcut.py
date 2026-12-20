"""바탕화면에 'VLog Maker' 아이콘 만들기 (설치.bat 이 실행해요)."""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    if sys.platform != "win32":
        print("윈도우에서만 바로가기를 만들어요.")
        return
    pyw = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
    if not os.path.exists(pyw):
        pyw = sys.executable
    script = os.path.join(HERE, "VLog Maker.pyw")
    # 폴더 안에도 더블클릭용 실행 파일을 만들어 둬요 (아이콘이 안 생겨도 이걸로 열 수 있게)
    with open(os.path.join(HERE, "VLog Maker 실행.bat"), "w", encoding="utf-8", newline="\r\n") as f:
        f.write('@echo off\nchcp 65001 >nul\ncd /d "%~dp0"\n'
                f'start "" "{pyw}" "{script}"\n')
    ps = f"""
$desk = [Environment]::GetFolderPath('Desktop')
if (-not $desk -or -not (Test-Path $desk)) {{ $desk = Join-Path $env:USERPROFILE 'Desktop' }}
Write-Host "바탕화면 위치: $desk"
$old = Join-Path $desk '브이로그 메이커.lnk'
if (Test-Path $old) {{ Remove-Item $old }}
$s = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $desk 'VLog Maker.lnk'))
$s.TargetPath = '{pyw}'
$s.Arguments = '"{script}"'
$s.WorkingDirectory = '{HERE}'
$s.IconLocation = '{os.path.join(HERE, "icon.ico")}'
$s.Description = '영상을 넣으면 자동으로 브이로그를 만들어요'
$s.Save()
if (Test-Path (Join-Path $desk 'VLog Maker.lnk')) {{ exit 0 }} else {{ exit 3 }}
"""
    fd, path = tempfile.mkstemp(suffix=".ps1")
    with os.fdopen(fd, "w", encoding="utf-8-sig") as f:
        f.write(ps)
    try:
        rc = subprocess.call(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", path])
        if rc == 0:
            print("바탕화면에 'VLog Maker' 아이콘을 만들었어요.")
        else:
            print("[!] 바탕화면 아이콘을 만들지 못했어요. 이 폴더의 'VLog Maker 실행.bat' 을 쓰세요.")
    finally:
        os.remove(path)


if __name__ == "__main__":
    main()
