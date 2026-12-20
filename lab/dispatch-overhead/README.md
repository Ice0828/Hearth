# Lab 2：dispatch 开销随节点数增长

## 概念

Vulkan compute 里每次 `vkCmdDispatch` 都有固定成本（GPU 前端调度、状态切换），
而一次 `vkQueueSubmit` + `vkQueueWaitIdle` 还有 CPU/驱动/中断的提交与等待成本。
这个实验分别测试：

- 空 command buffer 的一次 submit+wait 成本；
- 在一个 command buffer 里录 N 个「1 workgroup × 1 thread」的 trivial dispatch，
  再测整体平均到每个 dispatch 的时间。

## 怎么跑

```bash
cd <repo> && ./lab/dispatch-overhead/run.sh
```

同 Lab 1，脚本自带 RTX 协议（flock、qwen4-strata stop/start+trap、NVIDIA ICD、
timeout），不碰 Intel iGPU。

## 看什么

`emptySubmitMs`、`msPerSubmit`、`usPerDispatch`。N 小的时候 submit+wait 占比
高；N 大时 `usPerDispatch` 趋近 GPU 前端每次 dispatch 的边际成本。可以用
N=128 与 N=4096 两点估算边际斜率：`(Total(4096)-Total(128))/(4096-128)`。

## 本次实测（RTX 4060 Laptop，2026-12-19）

| dispatches | submits | ms/submit | us/dispatch |
|---:|---:|---:|---:|
| 0 (empty) | 100 | 0.02411 | — |
| 1 | 20 | 0.06805 | 68.05 |
| 16 | 20 | 0.02803 | 1.75 |
| 128 | 20 | 0.05119 | 0.40 |
| 1024 | 5 | 0.27964 | 0.273 |
| 4096 | 5 | 0.61116 | 0.149 |

结论：单次 submit+wait 约 **24 µs**；大量 dispatch 录进同一 command buffer 后，
RTX 4060 上边际 dispatch 成本约 **0.14 µs/次**（128→4096 斜率
`(611.16−51.19)/(4096−128) ≈ 0.140 µs`）。这个数字只说明 GPU 前端的原始
dispatch 成本；在 Hearth 的真实 decode 图里还有 descriptor 绑定、barrier、
小 kernel 启动/缓存等开销，所以 Adreno 730 上 1112 节点/步折合 ~143 µs/节点
（见 `docs/learning/03-vulkan-dispatch-barriers.md`），不能直接拿 0.14 µs 对比。
