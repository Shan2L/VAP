# Windows 本地控制台

## Windows 实验主控 V1

访问 http://localhost:18990/studio 或原有 Windows 入口，登录后统一进入「实验启动」。需要重复计时时，从「实验记录」旁的「批量实验」进入专用标签页。安装时将 studio.py、studio.html、studio.css、studio.js、public/shell.css 和 public/decisions.js 与 control.py 放在同一目录，保留每个主机原有适配脚本。固定口令只在本机校验，主控浏览器会话最长 8 小时。

1. 连接 Linux Head，选择可用 GPU、模型、TP 档位、轮次和服务目标。使用节点保存的 config.json，网页未保存的高级参数不会传入批次。仅支持单机纯 TP 和固定长度 random 计时。可在最小 TP 首轮计时结束时冻结假设，手动比例不包含通信和排队建模。
2. 检查批次后核对节点、镜像、卡位、请求数和 TP 顺序。确认后启动。Windows 进程维护单队列，关闭标签不取消，关闭主控或断线需人工核对。停止后续下发不会终止当前 Linux 运行。需要立即停止请用节点控制台。
3. 批次记录提供本机批次和当前节点的近期目录。多机记录按来源分开。已提交计划和批次报告保存在 %LOCALAPPDATA%/VAP/batches。网页未提交的草稿按主机和标签页保存。Linux 归档由原节点保管。
4. 实测对比可导入 scaling.json，按工作负载重算 SLO、比较实测前沿与假设，选择两个实测 Run ID 计算卡时。导出复核 JSON 包含来源、假设、选择和量化结果。更完整的成本情景和 Trace 工作区从原有「扩展诊断」和「性能分析」进入。

## 个人部署

控制台用 Python 标准库运行，监听 Windows 回环地址。双击部署目录的 Open-CSE8.cmd、Open-CSE17.cmd 或 Open-VAP.cmd 后访问 http://localhost:18990/ 。只有点击连接且本机校验通过，才调用对应的适配脚本。以当前 Windows 用户运行 Change-Password.cmd 设置或更改口令。更改口令不撤销已有的 Linux 浏览器会话。

本机适配脚本随个人部署保存。将 Control.ps1、control.py、control.html、Change-Password.cmd 和以下脚本放在同一目录。适配脚本使用当前用户已有的 SSH 配置或 WSL 会话，成功仅向标准输出写入短期一次性票据，失败返回非零状态。普通启动应调用 Control.ps1 并指定相应 Target。

| Target | 适配脚本 | Linux 回环映射端口 |
| --- | --- | --- |
| cse8 | CSE8.ps1 -TicketOnly | 18998 |
| cse17 | CSE17.ps1 -TicketOnly | 19007 |
| wsl | Open-VAP.ps1 -TicketOnly | 18992 |

在实验启动页编辑主节点，回车打开本机控制台，Esc 取消。控制台识别已配置的短名、完整域名和 SSH 别名。未知主机需要先添加本机适配脚本、对应的 PROFILES 条目和控制台选项。每个服务使用独立端口，草稿和设备检测结果按浏览器标签及来源隔离。

私有 SSH 路由、用户路径和口令校验文件不随源码分发。浏览器请求只能选择预配置目标。Linux 服务仍然验证自己的会话，服务器不会接收 Windows 口令。关闭页面不会停止 Linux 任务。适用于单人 Windows 工作站，勿对外转发控制台端口。
