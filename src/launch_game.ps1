# Starts TMNF through TMLoader (profile "default", with TMInterface),
# and tells the Python_Link plugin to listen on port 8478.
# Run from PowerShell:  .\src\launch_game.ps1
$port = 8478
Start-Process "$env:LOCALAPPDATA\TMLoader\TMLoader.exe" -ArgumentList "run TmForever `"default`" /configstring=`"set custom_port $port`""
