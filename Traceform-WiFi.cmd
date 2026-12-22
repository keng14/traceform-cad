@echo off
cd /d "%~dp0"
echo Trusted Wi-Fi only. This session shares Traceform over HTTP.
echo Keep this window open while using Traceform. Close it to stop the app.
"%~dp0runtime\Scripts\python.exe" app.py --lan
if errorlevel 1 pause
