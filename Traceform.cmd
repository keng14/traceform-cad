@echo off
cd /d "%~dp0"
echo Keep this window open while using Traceform. Close it to stop the app.
"%~dp0runtime\Scripts\python.exe" app.py
if errorlevel 1 pause
