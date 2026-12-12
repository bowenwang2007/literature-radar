# 运行与部署

Windows 和 Streamlit Community Cloud 使用同一个入口 `src/eduecon_radar/ui/app.py`。导航、海雾蓝主题、审核表单、论文库、书架和下载由相同的视图与存储服务提供。

| 环境 | 数据与权限 | 生命周期 |
| --- | --- | --- |
| 本地启动脚本 | 从本机配置读取个人库和可选的 API Key，绑定环回地址；支持检索、公开摘要补全与模型分析 | 决定、笔记和任务在本机长期保留 |
| 默认部署 | 从仓库内的公开书目为每个会话建立独立 SQLite 工作区，使用相同的审核、备注、书架与导出；停用外部检索及模型调用 | 会话释放时回收，需长期保存的内容可先导出 |

## Windows

按[本地运行说明](local.md)安装后运行 `.\run_web.ps1`。脚本以 `LITERATURE_RADAR_MODE=local` 启动服务并绑定到 localhost。应用进程自行读取本地配置。直接运行 Streamlit 而不设置模式时，使用临时工作区。

## Linux

在装有 Python 3.12 与 venv 的机器上，从仓库根目录启动同一个工作台。以下命令在环回地址打开访客工作区。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run src/eduecon_radar/ui/app.py --server.address 127.0.0.1
```

## Streamlit Community Cloud

选定项目仓库和分支，将 **Main file path** 填为 `src/eduecon_radar/ui/app.py`，Python 选择 **3.12**，设置为允许所有人访问。仓库根目录的 `requirements.txt` 安装项目及 Streamlit。**Secrets 留空**。无需上传数据库、个人文件或访问密钥。更新前核对部署分支与入口，发布后用两个未登录的独立窗口检查阅读、书架、下载及会话隔离。免费实例可能需要访客唤醒。

默认环境无论是否发现同名环境变量或本机数据库，都只使用 `config/public_papers.json` 构建种子库。服务进程最多同时保留 32 份访客工作区，每条会话备注上限为 1,000 个字符。会话结束或服务重启后，临时资料可被回收。免费托管的首次唤醒时间取决于平台。[平台部署说明](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

## 发布前检查

版本号只维护在 [包入口](../src/eduecon_radar/__init__.py)。Hatch 从同一个值生成安装包版本，发布标签使用带 v 的版本号。同步检查[发布说明](releases.md)、README 和截图。截图只使用仓库自带的公开书目，避免显示访客备注或本机信息。

从干净检出安装，避免本机的测试覆盖配置或历史数据影响结果。运行测试前确认环境没有真实模型密钥。源码包与 wheel 都应排除数据库、备份、导出、个人配置、访客临时工作区和核验缓存。

```sh
python -m pip install -e ".[dev]"
python -m ruff check src tests scripts/repair_doi_conflicts.py
python scripts/check_import_boundary.py
python scripts/check_packaging.py
python -m pytest
```

## 历史数据

只有来源证据一致时才修复历史记录。可选工具 [repair_doi_conflicts.py](../scripts/repair_doi_conflicts.py) 仅面向早期导入器混淆的无作者、无摘要、同刊同标题且卷期不同的条目。正常使用不需要运行。它先根据字段历史和 Crossref 数据只读核验，再要求关库后的独立备份与原文件逐字节一致。任一条证据不完整时整批拒绝写入。核验文件与备份留在本地。

## 维护

CI 在 Ubuntu 和 Windows 上从干净检出安装并检查同一入口。新增运行资源时同步检查 `pyproject.toml` 的源码包范围和 wheel 文件清单。共享书目记录 DOI、作者、期刊日期精度、短节选及译文，编者线索独立保存。论文和第三方摘要保留原有权利。个人数据库、缓存、导出、密钥与历史研究记录均保留在 Git 之外。

