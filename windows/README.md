# Windows 控制端启动方式

双击 `Open-VAP.cmd`（或运行 `powershell -ExecutionPolicy Bypass -File Start-VAP.ps1`），浏览器会打开 `http://localhost:18991/`。脚本会启动同级目录 `env\` 中安装的 VAP 控制服务，运行记录、Collection 与缓存保存在 `%LOCALAPPDATA%\VAP`。执行 `Start-VAP.ps1 -Stop` 可停止后台服务。

首次面向局域网或需要口令保护时，可先设置登录口令（需将 `VAP_HOME` 指向数据目录）：

```powershell
$env:VAP_HOME = "$env:LOCALAPPDATA\VAP"
.\env\Scripts\vap.exe password
```

连接目标 Linux GPU 服务器支持两种方式：
1. 直接复用当前 Windows 用户 `~/.ssh/config` 中的 SSH 免密密钥登录；
2. 在网页连接机器时输入用户名和密码（密码仅驻留内存或按用户选择安装 VAP 专用公钥，不会明文写入磁盘）。

目标 Linux 机器只需具备 SSH、Docker 和 ROCm GPU，不需要安装 VAP；实验在远端容器内独立完成，控制端休眠或重启后会自动重连恢复进度。
