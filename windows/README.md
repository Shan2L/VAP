# Windows 本地控制台

控制台用 Python 标准库运行，监听 Windows 回环地址。双击部署目录的 Open-CSE8.cmd、Open-CSE17.cmd 或 Open-VAP.cmd 后访问 http://localhost:18990/ 。只有点击连接且本机校验通过，才调用对应的适配脚本。以当前 Windows 用户运行 Change-Password.cmd 设置或更改口令。更改口令不撤销已有的 Linux 浏览器会话。

本机适配脚本随个人部署保存。将 Control.ps1、control.py、control.html、Change-Password.cmd 和以下脚本放在同一目录。适配脚本使用当前用户已有的 SSH 配置或 WSL 会话，成功仅向标准输出写入短期一次性票据，失败返回非零状态。普通启动应调用 Control.ps1 并指定相应 Target。

| Target | 适配脚本 | Linux 回环映射端口 |
| --- | --- | --- |
| cse8 | CSE8.ps1 -TicketOnly | 18998 |
| cse17 | CSE17.ps1 -TicketOnly | 19007 |
| wsl | Open-VAP.ps1 -TicketOnly | 18992 |

在实验启动页编辑主节点，回车打开本机控制台，Esc 取消。控制台识别已配置的短名、完整域名和 SSH 别名。未知主机需要先添加本机适配脚本、对应的 PROFILES 条目和控制台选项。每个服务使用独立端口，草稿和设备检测结果按浏览器标签及来源隔离。

私有 SSH 路由、用户路径和口令校验文件不随源码分发。浏览器请求只能选择预配置目标。Linux 服务仍然验证自己的会话，服务器不会接收 Windows 口令。关闭页面不会停止 Linux 任务。适用于单人 Windows 工作站，勿对外转发控制台端口。
