# Output 目录结构说明

## 📁 Output 目录的作用

`output/` 目录用于存储**训练好的 checkpoint**（模型权重），不是推理结果。

### 目录结构：

```
output/
├── emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz/  ← 训练配置名
│   └── emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz_20250110100/  ← 训练运行ID（时间戳）
│       ├── checkpoint_000030_loss_0.602.pth
│       ├── checkpoint_000035_loss_0.597.pth
│       └── ...
├── mercaptionplus_outputhybird_bestsetup_bestfusion_face_lz/
│   └── ...
└── ...
```

---

## 🎯 目录命名规则

### 命名格式：`{配置名}_{输入类型}_lz`

#### 1. **配置名部分**：
- `emercoarse` - 数据集名称（EMER-Coarse）
- `mercaptionplus` - 数据集名称（MER-Caption+）
- `ovmerd` - 数据集名称（OV-MERD）

#### 2. **配置参数**：
- `highlevelfilter4` - 高级过滤策略
- `outputhybird` - 输出类型（混合输出：description + ovlabel）
- `bestsetup` - 最佳设置
- `bestfusion` - 最佳融合方式

#### 3. **输入类型**（可选）：
- `face` - 使用人脸特征
- `frame` - 使用视频帧特征
- （无后缀）- 默认输入类型

#### 4. **标识符**：
- `lz` - 可能是作者标识或实验标识

---

## 📋 不同目录的含义

根据图片，你看到的5个目录：

### 1. `emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz`
- **数据集**: EMER-Coarse
- **输入**: 默认（可能是 face）
- **用途**: 在 EMER-Coarse 数据集上训练的 checkpoint
- **✅ 这是官方提供的预训练权重**

### 2. `mercaptionplus_outputhybird_bestsetup_bestfusion_face_lz`
- **数据集**: MER-Caption+
- **输入**: Face（人脸特征）
- **用途**: 在 MER-Caption+ 上训练，使用人脸输入

### 3. `mercaptionplus_outputhybird_bestsetup_bestfusion_frame_lz`
- **数据集**: MER-Caption+
- **输入**: Frame（视频帧）
- **用途**: 在 MER-Caption+ 上训练，使用视频帧输入

### 4. `ovmerd_outputhybird_bestsetup_bestfusion_face_lz`
- **数据集**: OV-MERD
- **输入**: Face（人脸特征）
- **用途**: 在 OV-MERD 上训练，使用人脸输入

### 5. `ovmerd_outputhybird_bestsetup_bestfusion_frame_lz`
- **数据集**: OV-MERD
- **输入**: Frame（视频帧）
- **用途**: 在 OV-MERD 上训练，使用视频帧输入

---

## ✅ 官方权重位置

### 根据文档，官方提供的权重是：

**`emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz`**

- **下载链接**: https://pan.baidu.com/s/1wtKBxHQP4eCUSAVuBrOzag?pwd=27sh
- **说明**: Training on mercaptionplus + input face
- **✅ 你已经下载并放置好了**

### 验证官方权重：

```bash
cd /data2/zxd/AffectGPT/AffectGPT/AffectGPT

# 检查官方 checkpoint
ls output/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz_20250110100/

# 应该看到：
# checkpoint_000030_loss_0.602.pth
# checkpoint_000035_loss_0.597.pth
# checkpoint_000040_loss_0.569.pth
# checkpoint_000045_loss_0.551.pth
# checkpoint_000050_loss_0.527.pth
# checkpoint_000055_loss_0.493.pth
# checkpoint_000060_loss_0.480.pth
```

---

## 🤔 为什么有这么多目录？

### 原因：

1. **不同的训练配置**：
   - 不同的数据集（emercoarse, mercaptionplus, ovmerd）
   - 不同的输入类型（face vs frame）
   - 不同的实验设置

2. **实验对比**：
   - 作者可能进行了多组实验
   - 对比不同配置的效果
   - 最终选择最佳配置（`emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz`）

3. **你的情况**：
   - 你只需要使用 **`emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz`**
   - 其他目录可能是：
     - 其他实验的 checkpoint
     - 或者你之前训练的 checkpoint

---

## 🎯 你需要关注的是

### ✅ 官方预训练权重（已下载）：
```
output/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz/
└── emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz_20250110100/
    ├── checkpoint_000030_loss_0.602.pth
    ├── checkpoint_000035_loss_0.597.pth
    └── ...
```

### 📝 推理结果（会自动创建）：
```
output/results-cmumosi/
output/results-meld/
output/results-iemocapfour/
... 等等
```

---

## ✅ 总结

### 问题1：这些目录是否包含官方权重？

**答案**：
- ✅ **`emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz`** - **是的，这是官方权重**
- ❓ 其他目录 - 可能是其他实验的 checkpoint，不是官方提供的

### 问题2：为什么内容是这样的？

**答案**：
- 不同的目录代表**不同的训练配置**
- 官方提供的是 `emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz`
- 其他目录可能是：
  - 不同数据集的训练结果
  - 不同输入类型（face vs frame）的实验
  - 你之前训练的 checkpoint

### 🎯 你现在需要做的：

1. ✅ **官方权重已就位**：`emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz_20250110100/`
2. ✅ **删除旧推理结果**：`rm -rf output/results-*`
3. ✅ **运行推理**：使用官方 checkpoint 重新推理

---

## 📝 验证官方权重

```bash
cd /data2/zxd/AffectGPT/AffectGPT/AffectGPT

# 检查官方 checkpoint 文件
ls output/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz_20250110100/*.pth

# 应该看到 7 个 checkpoint 文件（30, 35, 40, 45, 50, 55, 60）
```
