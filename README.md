# Green Screen Tracking · 绿幕跟踪换屏

给 Codex 一段带绿色设备屏幕的视频，再给一张图或一段录屏。它会跟踪屏幕四角，把内容贴入屏幕，保留前景遮挡和底片原声。同一条底片可以批量换图，重复使用跟踪数据。

Local perspective screen replacement for Codex. Track one green device display, insert images or video, and keep the original audio. All media processing runs locally.

## 一条命令安装

使用 [Skills CLI](https://github.com/vercel-labs/skills#quick-start) 安装到当前用户的 Codex。需要 Node.js 22.20+ 和 Git。

```bash
npx -y skills@latest add Nikoce/green-screen-tracking -g -a codex -y
```

只想在当前项目使用时去掉 `-g`。若 Windows PowerShell 阻止执行 `npx.ps1`，可将命令开头改成 `npx.cmd`。不使用 Node.js 时，也可以直接告诉 Codex：

```text
请使用 $skill-installer 安装 https://github.com/Nikoce/green-screen-tracking/tree/main/skills/green-screen-tracking
```

## 开始使用

在 Codex 中打开新会话，附上底片和替换素材。可以直接发送下面的指令。

> 用 $green-screen-tracking 把视频中 iPad 的绿幕换成这张图，保留手部遮挡和原声，确保结尾能看清右侧道具栏。

> 用 $green-screen-tracking 把这 5 张图分别换进同一条底片，复用跟踪数据，每张图导出一个 MP4。

**运行环境**　上面的安装命令只安装技能。实际渲染需要 Python 3.10+、支持 libx264 的 FFmpeg 及 ffprobe。首次运行时，Codex 可按技能说明检查环境，缺少 NumPy 和 OpenCV 时用 `--setup` 安装到独立虚拟环境。无需视频生成服务、API 密钥或其他剪辑项目。

## 直接在终端使用

进入 [技能目录](skills/green-screen-tracking) 后运行以下命令。在 Windows 上可将 `python3` 换成 `py -3`。示例中的文件名需替换为自己的路径。

```bash
python3 scripts/run.py --setup
python3 scripts/run.py --source plate.mp4 --insert level.png --out output --long-edge 1920
```

复用上一次的轨迹，批量插入静态图片和动态视频。

```bash
python3 scripts/run.py --source plate.mp4 --track output/tracking.json --insert second.png gameplay.mp4 --out batch
```

- 默认等比保留完整画面。动态插入只取画面，底片没有音轨时成片保持无声。
- 输出包括 MP4、末帧预览、抽帧总览和质检记录。首次跟踪还会生成 `tracking.json` 和内屏边线预览。脚本会拒绝与底片不匹配的轨迹和同名成片覆盖。
- 适合一块边缘可见、绿色较均匀的矩形内屏。多台设备、长时间遮挡、同色前景或极端侧角需要复核，可指定搜索范围及人工关键帧。

[查看运行参数、音频策略和轨迹修正方法](skills/green-screen-tracking/references/usage.md)
