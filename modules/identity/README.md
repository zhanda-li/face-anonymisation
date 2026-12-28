# 人脸身份识别

身份模块以 SFace 单位身份嵌入及注册原型进行闭集分类。105 类身份每类 6 张注册图像构建原型，2 张用于 Top-1 查询和匿名身份残留评价。

- `pins105_protocol.py`：固定划分、归档成员提取和 SHA-256 核验。
- `pins105_evaluate.py`：类别原型、身份查询与匿名身份复核。
- `pins_archive.py`：通过字节范围读取并缓存 Pins ZIP 成员。
- `design/`：本地数据审计脚本。
- `../../evaluation/benchmarks/lowres_pins_check.py`：48×48 身份复核。


`pins105_protocol.py` 从 `evaluation/records/Pins105测试协议.csv` 读取已确定的划分，字段为 `sample_id,class_id,archive_path,sha256,role`。每类对应 6 条 `gallery`、2 条 `probe`。原始图像、具体样本划分和审计输出均由使用者在本地管理。
