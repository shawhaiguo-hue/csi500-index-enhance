# data/

课程数据包不随仓库分发（约 200 MB）。将课程提供的 30 个 csv 解压到本目录后即可复现：

    data/
    ├── close.csv  amount.csv  adj_factor.csv  ...
    └── ...

`config.py` 的 `find_root()` 从代码目录逐级向上查找含 `data/` 的文件夹，
因此 `data/`、`utils/`、`data_io/` 必须与 .py 文件处于同一项目根目录。

若需从零重建数据，依次运行 `download_csi500.py`、`download_pit.py`（需要联网，
约 1 小时；baostock 有频率限制）。
