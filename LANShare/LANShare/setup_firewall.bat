@echo off
:: Run ONCE as Administrator on the RECEIVING PC (right-click -> Run as administrator)
title LANShare - Windows Firewall setup
net session >nul 2>&1
if errorlevel 1 (
    echo This script must be run as Administrator.
    echo Right-click it and choose "Run as administrator".
    pause & exit /b 1
)
netsh advfirewall firewall delete rule name="LANShare TCP 50506" >nul 2>&1
netsh advfirewall firewall delete rule name="LANShare UDP 50505" >nul 2>&1
netsh advfirewall firewall add rule name="LANShare TCP 50506" dir=in action=allow protocol=TCP localport=50506 profile=any
netsh advfirewall firewall add rule name="LANShare UDP 50505" dir=in action=allow protocol=UDP localport=50505 profile=any
echo.
echo Done. LANShare can now receive files and be discovered on the LAN cable.
pause
