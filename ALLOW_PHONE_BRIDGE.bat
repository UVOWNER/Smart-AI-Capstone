@echo off
setlocal
echo Allowing Smart Study Phone Snap Bridge (TCP port 3012) through Windows Firewall...
netsh advfirewall firewall delete rule name="Smart Study Phone Bridge (3012)" >nul 2>&1
netsh advfirewall firewall add rule name="Smart Study Phone Bridge (3012)" dir=in action=allow protocol=TCP localport=3012 profile=any
if errorlevel 1 (
  echo.
  echo Right-click ALLOW_PHONE_BRIDGE.bat and choose "Run as administrator"!
) else (
  echo.
  echo SUCCESS! Phone Snap Bridge port 3012 is now allowed on Windows Firewall.
)
pause
