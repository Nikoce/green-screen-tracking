# 操作参考

命令在 [SKILL.md](../SKILL.md) 设置的 `$entry`、`$python` 之后执行。源文件、替换素材和输出目录均使用本机路径。支持中文和空格。脚本不会把素材打包进技能。

## 本地环境

从技能实际安装目录运行。Windows 示例使用 Python 启动器，macOS 或 Linux 可以将 `py -3` 换成 `python3`。需要 Python 3.10+、FFmpeg 和 ffprobe，FFmpeg 需支持 libx264。

```powershell
py -3 scripts/run.py --check
py -3 scripts/run.py --setup
py -3 scripts/run.py --help
```

`--check` 只读检查。缺少 NumPy 或 OpenCV 时才需要 `--setup`，它会在 `~/.cache/green-screen-tracking/venv` 创建独立环境，从配置的 Python 包源安装二进制依赖。FFmpeg 和 ffprobe 必须已在 PATH 中。也可自行安装 `scripts/requirements.txt` 后直接用该环境运行 `scripts/screen.py`。

## 批量与复用

```powershell
& $python $entry --source '底片.mp4' --out '本次项目/轨迹' --track-only
& $python $entry --source '底片.mp4' --track '本次项目/轨迹/tracking.json' --insert '图一.png' '图二.jpg' '玩法.mp4' --out '本次项目/原构图' --long-edge 3840
& $python $entry --source '底片.mp4' --track '本次项目/轨迹/tracking.json' --insert '图一.png' --out '本次项目/近景' --long-edge 1920 --end-zoom 1.14
```

一条底片只跟踪一次。输出文件名来自插入素材的文件主名，若重名则分目录或给素材副本独立命名。目录中已有同名结果会停止，保留旧版。未传 `--track` 时会自动检查输出目录里的 `tracking.json`。底片被裁切、改速、调色、重新编码或更换后，使用新目录重新跟踪。旧版 OpenMontage 的逐帧数组可通过 `--track` 传入，要求同目录有 `asset_manifest.json`，其中单个底片的 SHA-256 与当前视频一致。

| 参数 | 行为 |
|---|---|
| `--fit contain` | 等比完整显示，深色留边。另有 `cover` 居中裁切、`stretch` 拉伸。 |
| `--inset 0.008` | 每边内缩 0.8%，需贴边可设 0。 |
| `--screen-aspect 9:16` | 设备正视时的内屏宽高比。默认从面积较大的有效帧估计一个固定比例。 |
| `--long-edge 1920` | 按底片比例输出偶数尺寸，不传时沿用底片尺寸并取偶数。 |
| `--end-zoom 1.14 --zoom-seconds 2.75 --hold-seconds 1.5` | 片尾以画面中心推近并保持，脚本会按内屏边缘余量限制幅度。实际倍率看 `actual_end_zoom`。 |
| `--insert-end loop` | 让短视频循环。默认 `hold`，长视频随底片结束。每帧从底片开头计时，即使屏幕被遮住插入视频也继续播放。 |
| `--crf 15` | H.264 编码质量，值低通常更清晰、文件更大。 |
| `--mute` | 仅在明确要求静音时使用。默认复制兼容的底片音轨，其他格式转 AAC。 |

底片与动态插入支持常见 MP4、MOV、MKV、WebM 等本地视频，优先使用方形像素的 SDR 文件。输入带旋转标签时坐标以显示方向为准。帧率元数据不一致时脚本按平均帧率转为恒定帧率，需复核时长和同步。HDR、非方形像素及特殊旋转先规范化并复核。静态素材支持 PNG、JPEG、BMP、WebP、TIFF，透明部分铺深色。

## 修正轨迹

`tracking.json` 的 `frames` 按 0 起算。每帧 `quad` 是内屏四角，`exposure` 表示转场亮度系数。`detected` 为直接识别，`interpolated` 为短缺口估算，`anchor` 为指定坐标，`missing` 为失跟，`imported` 为旧项目轨迹。

- 绿植或多块屏幕干扰时，用 `--roi X Y W H` 框住设备活动范围，覆盖整个运动轨迹。坐标按底片的原始显示像素填写。
- 对跳变或遮挡，在关键帧图上量取绿幕内缘，按左上、右上、右下、左下顺序写入 UTF-8 的 `anchors.json`。帧号是字符串，坐标相对于整帧左上角。示例数值需按实际素材替换。

```json
{
  "0": [[128,83],[511,83],[511,298],[128,298]],
  "20": [[131,84],[514,84],[514,299],[131,299]]
}
```

```powershell
& $python $entry --source '底片.mp4' --out '本次项目/校正' --track-only --roi 64 40 520 310 --anchors 'anchors.json' --max-gap 12
```

`--max-gap` 是允许前后都有可靠位置的缺口插值帧数，默认约 1 秒。指定 0 可禁止插值。若跨镜头位置不同，在切点前后分别给锚点或分段跟踪。首尾缺失不会盲目外推。只有检查过缺失区间确实完全遮挡、设备离场或无需替换，才用 `--allow-missing` 让这些帧原样通过。长时间遮挡、同色衣物、绿幕上有追踪十字或大块反光，可能需要额外转描遮罩。

## 复核

`review_ranges` 的帧号包含两端。对可疑区间从成片提取无损帧，按原始像素检查，避免只看缩略图。下例提取第 97 帧。

```powershell
ffmpeg -v error -n -i '本次项目/原构图/图一.mp4' -vf 'select=eq(n\,97)' -frames:v 1 '复核097.png'
```

`green_rim_review` 标记了需要复查的边缘偏绿帧段。脚本每帧沿内屏边缘取样 512 点，至少 5 点明显偏绿就会提示。素材、反光和背景本身的绿色也可能触发，需看原片比对。`max_encoded_luma_mae` 是编码前后屏幕区域的最大帧平均亮度绝对差，不能单独证明换屏成功。`last_screen_width` 是末帧内屏上沿的像素宽度，包含留边。失败时可能留下带 `.partial.mp4` 后缀的诊断文件，请勿交付。
