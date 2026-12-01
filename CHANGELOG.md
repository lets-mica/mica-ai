# Changelog

本项目的所有显著变更都会记录在此文件中。版本遵循 [语义化版本](https://semver.org/lang/zh-CN/) 规范。

## [1.0.3] - 2026-12-01

### ✨ 新增能力

- 🎬 `mica-ai-track` 扩展为**逐帧推理管线 + 轨迹行为事件**（仍是零模型、零新增模块、零新增 Starter）：
  - `ByteTracker.update(List<BBox>, long timestampMs)` 新重载，`Track` 增加有限长度轨迹点历史、首末见时间、按真实时间差计算的**像素/秒速度**与八方向标签；无时间戳的旧 `update(List<BBox>)` 保持兼容
  - 新增 `TrackEventEngine`（检测框 + 采集时间戳 → `FrameResult` = 轨迹 + 事件）与四条纯几何规则：`LineCrossingRule`（越线 + 方向）、`RoiCounterRule`（矩形/多边形 ROI 进出计数，轨迹消失补发离开）、`DwellRule`（按**真实毫秒**判定滞留，不把帧数当时长）、`DirectionRule`（折返/U-turn）
  - 全部不引 `mica-ai-common` / ONNX / OpenCV / Spring；**有状态、一路流一个实例**，故 Starter 刻意不提供 `TrackEventEngine` Bean
  - example 新增 `/scenario/video-events/analyze`：输入连续帧检测框数组，返回逐帧轨迹与事件流；**不解码视频**，RTSP/取帧归 `mica-video`
- ✂️ `mica-ai-detect` 新增**切片推理**（`SlicedDetectEngine`）：大图切成多片分别推理后合并回原图坐标系，**零新增模型、零新增依赖** —— 复用同一份 `DetectConfig` 与同一个 `DetectEngine`（`DetectModelFamily` 顺带补齐 `padValue` 契约，切片补齐边缘时与整图 letterbox 用同一填充值）。切片边长恒等于模型输入边长（这样 letterbox 缩放比才为 1、每片与整图推理的预处理契约完全一致），边缘切片按模型族填充值补齐（不补齐会被 letterbox 放大，小目标优势归零），重叠率默认 `0.25`（没有重叠时边界物体会被切两半，跨片合并压不住 → 输出「半个物体」）；跨片合并复用整图 NMS 语义（类别互斥规则随模型族），策略可选 `IOU_MERGE` / `KEEP_ALL`；切片数上限默认 64，超限直接失败并给出调整提示（算力约为「整图 × 切片数」）。配套 `mica.ai.detect.sliced.*` 配置块、Starter 自动装配，以及 example 端点 `POST /detect/sliced`、`/detect/sliced-compare`（整图 vs 切片并列对比，直接给出「整图漏掉、切片抓到」的框与算力代价倍数）、`/detect/sliced-annotate`、`/detect/sliced-grid`（切片网格可视化）
- 🎥 `mica-ai-track` 新增**相机运动补偿**（`MotionModel` / `AffineMotionModel`）：球机云台转动、车载 / 无人机挂载摄像机移动、手持抖动时，静止目标的框在图像里整体位移，轨迹框与检测框的 IoU 直接塌陷 → 轨迹断裂、ID 换新 → 越线 / ROI 进出 / 滞留 / 折返事件全部失真。补偿采用**参考帧**语义 —— 跟踪器内部（Kalman 状态、匹配代价矩阵）一律在「跟踪器创建那一刻的图像坐标系」里计算，每帧检测框先经 `toReference()` 变换回参考帧再参与匹配，相机运动对匹配零影响（比 BoT-SORT 式「把轨迹框往前推一帧」更彻底：后者会把相机运动重复计入 Kalman 速度，匀速平移时反而更差）；轨迹点与对外框仍是当前帧 / 图像坐标（ROI、越线判定用它），轨迹点额外携带可空的参考帧中心，速度与方向优先用参考帧坐标计算 → 得到目标在世界里的真实运动而非表观运动，未启用补偿时参考帧坐标为 `null`、行为与历史版本逐位一致。`AffineMotionModel` 为 2×3 仿射（平移 / 旋转 / 缩放 / 剪切，支持 `append` 逐帧累积、`compose` 复合、退化矩阵逆退化为恒等），**运动估计由调用方逐帧喂入**（图像 GMC 特征匹配或 PTZ 角度推出的近似仿射均可），模块仍保持零模型 / 零 ONNX / 零 OpenCV / 零 Spring；配套 example 端点 `POST /scenario/video-events/analyze-with-motion`（同一份输入并列输出「有补偿 vs 无补偿」）与 `/scenario/video-events/motion-demo`（零输入合成演示：相机横摇 + 世界静止目标，无补偿 ID 断裂 / ROI 重复计数，有补偿 ID 稳定 / 速度归零）
- 🔭 example 新增**小球机巡检**组合场景（`pipeline/inspection/InspectionPipeline` + `POST /scenario/inspection/analyze`、`/scenario/inspection/annotate`）：把「切片检测 → 相机运动补偿跟踪 → 行为事件」串成一条真实链路 —— 切片负责「看得见」（远处小目标按原像素推理）、补偿负责「跟得住」（相机横摇时轨迹 ID 不断裂）、事件规则负责「判得准」（越线 / ROI 进出 / 滞留 / 折返）；上传多帧监控画面即可返回逐帧轨迹（**图像坐标** `cx/cy` + **参考帧坐标** `refCx/refCy`）、事件流与汇总，`annotate` 端点另行输出最后一帧的标注 PNG（轨迹框 + id + 轨迹点连线）；同一轮还补上 `POST /scenario/video-events/analyze-with-motion`（带每帧相机运动增量的逐帧分析，并列输出「有补偿 vs 无补偿」）与 `/scenario/video-events/motion-demo`（零输入合成演示：相机横摇 + 世界静止目标，无补偿 ID 断裂 / ROI 重复计数，有补偿 ID 稳定 / 速度归零）
- 📷 `mica-ai-barcode` —— 二维码 / 一维条码解码：**纯算法、零模型**，只依赖 `com.google.zxing:core:3.5.3`（3.6.0 起要求 Java 11+，故锁在 JDK 8 线的最后一个版本），不引 ONNX Runtime / OpenCV / `javase`（规避 AWT headless 依赖）；核心是 `HybridBinarizer + TRY_HARDER` 起步的**多策略回退链**——失败后依次做 ×2 / ×3 最近邻放大、2×2 带重叠分块扫描、`GlobalHistogramBinarizer` 回退，支持一图多码与 20+ 种码制；输入走自带像素载体（`byte[]` / 灰度 / RGB），与 OpenCV `Mat` 解耦；配套 `mica-ai-barcode-spring-boot-starter`（`mica.ai.barcode` 前缀，**零配置**即可注入 `BarcodeEngine`）
- 智能文档流水线新增条码阶段：`docalign` 拉正 → `classify` 整图方向 → **`barcode` 条码解码** → `layout` 版面 → `textline` 文本块转正 → `enhance` 超分。条码放在**原分辨率、超分之前**跑——一维码经缩放会直接失效；example 同步新增 `/barcode/decode` 与 `/scenario/document/process` 的条码结果字段

### 🔧 修复

- 🚗 修正 `mica-ai-plate` 车牌**判型全错**（issue #IKYTMI）：颜色分类器的标签顺序与官方 `PLATE_TYPE_*` 常量错位一格（本地按 0 黄 / 1 蓝 / 2 绿 解析，实际为 **0 蓝 / 1 绿 / 2 黄**），且预处理把官方 `encode_images` 的 **BGR** 通道换成了 RGB —— 两者叠加导致蓝牌一律被判成 `YELLOW_SINGLE`、绿牌被判成 `BLUE`。现已按官方契约（**BGR** 通道 + `/255`、索引 0 蓝 / 1 绿 / 2 黄）重写，测得同一批牌面的分类置信度回到 0.9995 量级
- 🚗 修正 `mica-ai-plate` 检测器的**通道顺序**：letterbox 后多换了一次 BGR→RGB，实际喂进模型的是 BGR 而官方 `detect_pre_precessing` 用的是 RGB，导致检测置信度整体偏低 0.04~0.11、单双层判别不准（蓝牌被当成双层牌）；现改为与官方一致的 RGB 通道
- 🚗 修正 `mica-ai-plate` 的 **NMS 按层分组**：同一辆车的单层框与双层框此前互不压制，一次调用会返回同一张车牌的两条结果（类型还不一致）；现与官方一致地跨层压制，只保留得分最高的框
- 🚗 修正 `mica-ai-plate` 的**判型触发条件**：官方仅在车牌号长度 ≥ 7 时判型，本地此前对任意长度的识别结果都做判型；现改为长度 ≥ 7 才判型，规则未命中再走颜色分类兜底
- 🖥️ 修正示例页能力卡片的请求格式错配：`o: 'json'` 的卡片被统一路由到「JSON 请求体」处理器，带文件的卡片没有文本域 → `area.value` 抛空指针，**整页脚本在解析阶段就 ReferenceError、所有示例一起加载不出来**；现改为按卡片字段判定请求格式（带文本域 → JSON 请求体，带文件 → multipart），JSON 处理器对缺失文本域也做容错。这同时修好了「人脸能力 / 其他能力」里 **22 张上传卡片**（人脸检测、活体、特征、1:1、1:N、人证核验、质量、表情、版面、文档角点、文本行方向、图像分类、目标检测、切片检测、整图 vs 切片、检测+跟踪、车牌、文件类型、验证码、条码等）此前一律以 JSON 打到 multipart 端点、必然 415 的老问题；并补上示例页的行为守卫（用 node 驱动页面脚本逐张校验能力卡片的请求格式，环境缺 node 时跳过）

### 🧪 选型结论（已固化进单测）

- 条码解码选型结论已固化进单测 `BarcodeSamples` / `BarcodeEngineTest`（16 档合成退化样本 × N=12）：固定 `HybridBinarizer` 在模糊图上反而弱于 `GlobalHistogram`，故必须做策略回退；**多尺度重试**（<2ms）把 1px 小码与 σ=2 模糊从 0% 拉到 100%；**多码场景 2×2 分块扫描 100%，优于 OpenCV `detectAndDecodeMulti` 的 75% 且快约 10 倍** ⇒ 不引入 WeChatQRCode（属 `opencv_contrib`，且是 Caffe 模型，收益/成本极差）
- 同期评审推翻了「PULC 补 7 个模型 = 0 行 Java」的假设：`person_attribute` / `vehicle_attribute` 的官方契约是 `256×192` / `192×256` 非正方形输入 + **裸 logits** 输出 + 分组 argmax 分组阈值后处理，与 `ClassifyConfig` 的 `multiLabel` + 单一阈值语义不匹配，**不纳入本轮**

---

## [1.0.2] - 2026-11-01

### ✨ 新增能力

- 🎯 `mica-ai-detect` —— 通用目标检测（COCO 80 类）：`DetectEngine` 输出带类别与置信度的检测框，默认走 NanoDet-Plus（416×416，3.62MB，CPU 友好），换 YOLOX-s（640×640，34.2MB，精度更高）只需成对改 `family` + `inputSize` 两个配置项；配套 `mica-ai-detect-spring-boot-starter`（`mica.ai.detect` 前缀）零配置注入
- 🧭 `mica-ai-track` —— ByteTrack 多目标跟踪：**纯算法、零模型**，把逐帧检测框交给 `ByteTracker#update` 即得稳定 track id 与轨迹年龄，高低分双阈值可配；配套 `mica-ai-track-spring-boot-starter`（`mica.ai.track` 前缀）自动装配 `ByteTracker` Bean
- 👤 `mica-ai-humanseg` —— PP-HumanSeg V2-Lite 人像分割（192×192，5.88MB）：输出人像 alpha 掩码，可直接取透明底 PNG、换底色合成或自取原尺寸掩码；与通用抠图 `mica-ai-matting` 拆成两个模块（人像语义 vs 通用显著性，模型契约不同不能互换），竖版同族模型可外置替换；配套 `mica-ai-humanseg-spring-boot-starter`（`mica.ai.humanseg` 前缀）
- 📸 `mica-ai-docalign` —— DocAligner 文档角点检测 + 透视矫正：一步把手机拍的歪文档拉平成正视图，也可只取四角点自行处理，或按指定尺寸（如 A4 2480×3508）输出矫正图；`lcnet100` 4.55MB 入库，fastvit 同族可外置替换；配套 `mica-ai-docalign-spring-boot-starter`（`mica.ai.docalign` 前缀）
- ✨ `mica-ai-enhance` —— Real-ESRGAN 图像超分：**4 倍**放大（480×360 → 1920×1440），大图自动 tile 切分推理后再拼接，tile 尺寸与重叠可调；`realesr-general-x4v3` 2.33MB 入库，同族完整版可外置替换；配套 `mica-ai-enhance-spring-boot-starter`（`mica.ai.enhance` 前缀）
- 🔎 `mica-ai-classify` —— PaddleClas PULC 通用图像分类：一个 `ClassifyEngine` 绑定「一个模型 + 一份 label_list」，返回 Top-K 与全量概率，单标签与多标签（如表格 6 属性各自独立 sigmoid）都支持；首批 4 个模型入库 —— 整图方向 / 清晰度 / 人物存在 / 表格属性（4.14–6.79MB），label_list 与模型强耦合、缺失即启动失败，其余 PULC 模型同契约可外置；配套 `mica-ai-classify-spring-boot-starter`（`mica.ai.classify` 前缀，多模型各自声明 Bean）

### 📦 模型与构建

- 本次新增能力依赖的模型全部随仓库分发且单文件 <50MB：NanoDet-Plus 3.62MB、YOLOX-s 34.2MB、PP-HumanSeg V2-Lite 5.88MB、DocAligner lcnet100 4.55MB、Real-ESRGAN x4v3 2.33MB、PULC 4 个 4.14–6.79MB；多目标跟踪不引入任何模型
- 换模型一律走 `model-path` 外置、Java 侧无需改动：fastvit、realesr 完整版等未入库同族直接指向本地路径，其余 PULC 模型先用 `paddle2onnx` 离线转换再外置
- **新增顶层 `NOTICE`**：逐项署名第三方模型权重的来源与许可 —— eDifFIQA-Tiny 标注 CC-BY-4.0 并内嵌署名要求，Real-ESRGAN 内嵌 BSD-3-Clause 全文，其余 Apache-2.0 / MIT 模型集中列出，便于下游合规分发
- **CI 补上 `mica-ai-example` 构建**：此前主矩阵用 `-P !develop` 排除 example，导致它的 54 个测试从不参与 CI；新增独立 job 保留 develop profile 跑通示例模块
- **发版脚本不再跳过测试**：`deploy.sh` 原先固定带 `-DskipTests`，发版流程完全不跑测试；现已去掉，发版前必须全量测试通过

### 📚 文档

- **补齐 3 个缺失的 README**（`mica-ai-track` 核心模块、detect / track 两个 Starter），并修掉 6 处断链（含指向已删除文档的链接）；`mica-ai-core` / `mica-ai-starters` / `model-tools` 三个聚合 README 从 1.0.0 时代的 3 / 5 / 7 个能力更新到实时的 13 / 13 / 12 个
- 根 README 能力表补上「人脸质量评估」（eDifFIQA-Tiny，**CC-BY-4.0**）与「表情识别」两行，致谢补 PaddleOCR / PaddleClas-PULC / ByteTrack，License 段加 CC-BY-4.0 署名提示；模型路径示例统一从误导性的 `classpath:models/xxx.onnx` 改指向仓库内真实的 `model-tools/<cap>/models/` 路径

### 🔧 行为变更（对调用方可见）

- **所有能力的模型路径改为必填，不再有「内置 classpath 兜底」**：此前 11 个配置类在 `model-path` 为空时会回退到 `classpath:mica-ai/models/...`，但模型随仓库分发、**从不打包进 jar**，该兜底恒不命中——用户不配路径就会看到「classpath 资源未找到」并被错误地引向「往 classpath 放模型」。现在改为 `model-path` 必填，未配置时启动即 fail-fast，错误消息直接指向 `model-tools/<cap>/models/` 下的文件
- **用户显式配置的路径仍支持 `classpath:` 前缀**：只是不再由框架替用户猜测路径，`classpath:` 资源由 `OnnxModelSession` 统一解析；`mica-ai-classify` 的 `labels-path` 一并补上了 `classpath:` 支持（此前只有文件路径）
- **移除 9 个 `createDefault()` 工厂方法**（`MattingEngine` / `TextLineEngine` / `HumanSegEngine` / `FiletypeDetector` / `DocAlignEngine` / `PlatePipeline` / `LayoutPipeline` / `DetectEngine`）：这些方法依赖上述死兜底或未填的必填路径，**从来没有成功过**，一律在构造期抛 `MicaAiException`；现在改为编译期报错，调用方需显式传入模型路径
- **`DetectModelFamily.getResource()` 更名为 `getModelFile()`**，取值改为仓库内真实文件名（`object_detection_nanodet_2022nov.onnx` / `object_detection_yolox_2022nov.onnx`），用于缺模型时的报错提示
- **配置参数校验统一抛 `MicaAiException`**：各能力的 `Config#validate()` 不再抛裸 `IllegalArgumentException`，与 AGENTS.md 的异常约定对齐；`mica-ai-track` 因刻意零依赖（不引 `mica-ai-common`，避免拖进 ONNX Runtime）保留 JDK 原生异常，作为显式例外写进 AGENTS.md
- **`mica.ai.face.enabled` / `mica.ai.track.enabled` 补进配置属性类**：这两个 Starter 的自动装配本就按 `enabled` 开关判定，但属性类里没有对应字段，与其余 11 个 Starter 不一致；补齐后文档、绑定与装配三者对齐

### 🧪 示例与集成

- `mica-ai-example` 聚合全部 13 个 Starter，新增 detect / track / humanseg / docalign / enhance / classify 六个控制器（目标检测与调试图、跟踪与检测+跟踪、人像抠图与换底、文档角点与拉平、4 倍超分、PULC 分类），并给 face 补上人脸质量评估与表情识别端点；`application.yml` 同步补齐各能力配置，内置示例页新增对应能力卡片
- 分类能力演示 PULC 多模型用法：starter 一个引擎只绑一个模型 + 一份 label_list，示例用自有前缀 `mica.example.classify.models` 声明另外 3 个模型并按需懒加载，`/classify/classify` 传 `model` 参数即可切换
- Starter 自动装配测试从 13 项扩到 56 项、13 个 Starter 全覆盖，新增能力全部覆盖「关闭时不装配」「指向真模型时装配出可用引擎」「模型与配套 label_list 缺一即 fail-fast」三类断言；补测试的 5 个 Starter（face / filetype / layout / plate / track）为此把映射逻辑抽成包级 `toConfig()`，测试直接调用**真实装配链**而非重抄 builder，漏装配一个字段即失败
- `mica-ai-example` 新增**组合场景**示例，把多个模型能力编排成完整业务链路，REST 端点挂在 `/scenario/*`（`/scenario/document/*` 智能文档流水线、`/scenario/idphoto/*` 证件照一键生成），内置示例页新增「组合场景」标签页，一次调用即返回阶段报告与成片
- 📄 **智能文档流水线**：串联 docalign 拉正 → classify 整图方向 → layout 版面与阅读顺序 → textline 文本块转正 → enhance 超分共 5 个模型能力；每个阶段可单独关闭，依赖缺失（如 layout 模型 125MB 不随仓库分发）自动降级并在报告中说明原因而不是报错，几何与语义阶段都在原分辨率上跑、画质增强放最后以免后续检测在 4 倍图上变慢
- 🪪 **证件照一键生成**：串联 face 检人脸 → face 质量评估 → matting/humanseg 抠像换底 → 按证件照规范裁剪 → enhance 超分；支持一寸等 6 种尺寸规格与白/蓝/红三种底色，头顶留白 7%、头高占比 75%、水平居中，越界部分用底色补齐而不拉伸人脸；人脸质量分始终评估并回填到报告，**是否因质量不达标而拒绝出片由 `qualityGate` 参数控制、默认放行**；示例页的参数改为下拉框（尺寸规格 / 底色 / 掩码来源 / 质量门控，选项直接对应后端枚举），**质量门限用滑动条实时调节**，门控选「放行」时滑动条自动置灰
- 实测确认 PULC `text_image_orientation` 的标签语义是**图片当前相对正立的顺时针角度**（而非「需要旋转的角度」），修正须逆时针转 `label` 度；按直觉的「顺时针转 `label` 度」在 90°/270° 上正好转反 —— 结论已写入 `model-tools/classify/README.md` 并固化为集成测试
- 示例页「其他能力」按**任务性质**重排为 4 组（📄 文档处理 / 🖼️ 图像处理 / 🎯 检测与跟踪 / 🔍 识别与校验）而不是按模块平铺，同组能力通常出现在同一条业务链路上；顺带补上 3 个端点早已存在但未上页的接口（`/matting/cutout-on-color`、`/matting/mask`、`/humanseg/mask`）
- 😊 **人脸表情识别（7 类）**：标签顺序与模型 argmax 索引严格对应（0 愤怒 / 1 厌恶 / 2 恐惧 / 3 开心 / 4 平静 / 5 悲伤 / 6 惊讶），事实来源取 OpenCV Zoo 官方 `facial_fer_model.py` 的 `_expression_enum` 而非输出维度猜测；输入张量为 NCHW，预处理与官方管线逐位一致（BGR→RGB → `(x/255-0.5)/0.5` → 通道前置），人脸质量评估共用同一契约；模型输出为原始 logits，由 `ExpressionRecognizer` 内部 softmax 后取 argmax
- ✨ **图像超分独立功能**：示例页新增「图像超分」顶层标签页，左侧是**可拖动分割条的原图 / 超分对比视图** —— 选中文件后浏览器本地解码**立即预览原图**（默认适应窗口，可切「原图大小」看原始像素），右半边盖「待生成」提示；缩放档位（原图大小 / 适应窗口 / 200% / 400% / 800%）**以原图为基准**，4× 模型下 400% 正好是超分图 1:1，一拖分割条就是像素级对比；右侧上传区可选**输出倍率**（2×/3×/4×，低于模型原生倍率时先按 4× 推理再面积平均降采样，边缘比直接插值更实）与**处理档位**（tile 128/256/512，每个档位一套独立引擎、按需创建后复用）；配套新增 `/enhance/upscale-detail` 端点，一次推理同时返回**实际送入模型的原图**与超分图（base64）及尺寸 / 倍率 / 耗时 —— 两侧严格同源，对比不会出现「拿大图比小图」的错觉；输入长边超过 1200 像素时先等比缩小再超分，并在响应里如实标记 `preDownscaled` 与上传时的原始尺寸

## [1.0.1] - 2026-10-24

### ✨ 新增能力

- ✂️ `mica-ai-matting` —— U²-Net `u2netp` 通用抠图（显著性目标检测）：`MattingEngine` 提供原尺寸 alpha 掩码、透明底 PNG（BGRA）、纯色底合成、二值掩码四组输出
  - 模型 `u2netp.onnx` **4.36 MB**（Apache-2.0，[danielgatis/rembg](https://github.com/danielgatis/rembg) 打包 [xuebinqin/U-2-Net](https://github.com/xuebinqin/U-2-Net)），**随仓库分发**
  - I/O 实测（onnxruntime 1.30）：输入 `input.1 [1,3,320,320]` float32；输出 **7 个** `[1,1,320,320]`，索引 0 即 d0，索引 1..6 为 deep supervision 中间输出，推理须忽略
  - d0 **已内置 Sigmoid**（实测落在 `[0,1]`），不要重复 sigmoid；`minMaxNormalize`（默认开）保留 rembg 参考行为，对低对比度输入实测放大 ~470×
  - 预处理 ImageNet 归一化（**RGB** 顺序）；实测通道顺序敏感、`mean/std` 绝对值不敏感（对照实验见 `model-tools/matting/scripts/probe_preprocess.py`）
  - 输出节点名不可依赖（数字名 `1959`..`1965`），定位策略显式化为可配置的 `output-select`（`AUTO` / `FIRST` / `D0`），默认 `AUTO` 为先名称提示、再校验「7 个同形输出」取首个
- 🔌 `mica-ai-matting-spring-boot-starter`（`mica.ai.matting` 前缀）：`@Bean(destroyMethod = "close")` + `@ConditionalOnMissingBean`；`MattingPropertiesTest` 覆盖配置绑定、默认值一致性，并通过 `MattingAutoConfiguration#toConfig` 校验**真实装配链**（不重抄 builder，漏装配即失败）
- 🔤 `mica-ai-textline` —— PP-LCNet 文本行方向分类（0° / 180°）：`TextLineEngine` 提供「只判定」（`classify*` → `TextLineOrientationResult`）与「判定+转正」（`uprightBytes` / `rotateIfUpsideDown`）两组能力，典型用途是 OCR 流水线前置转正
  - 模型 `PP-LCNet_x1_0_textline_ori.onnx` **6.46 MB**（Apache-2.0，[PaddlePaddle/PaddleX](https://github.com/PaddlePaddle/PaddleX) 文本行方向分类，paddle2onnx 转换产物），**随仓库分发**
  - I/O 实测（2026-09-21）：输入 `x [N,3,80,160]` float32；输出 `fetch_name_0 [N,2]` float32 **原始 logits**（未 softmax）；类别顺序来自官方 `inference.yml` 的 `label_list: [0_degree, 180_degree]`
  - ⚠️ **H=80 / W=160，别写反**：官方 `ResizeImage: {size: [160, 80]}` 是 PaddlePaddle 的 **(宽, 高)**；构造期比对模型输入形状与 `input-width` / `input-height`，不一致直接 `MicaAiException` 快速失败
  - ⚠️ **真实数据置信度远低于合成图**：合成文本行饱和到 `logits=[+1.0, +0.0]` → `p=0.7311`；官方真实样例倒置态仅 `p≈0.5772`，已逼近默认阈值 `0.5`。默认保留 `0.5`，但 README / yml 均记录「误旋转代价高时调到 0.6~0.7 让拿不准的行保持不动」
  - 通道顺序默认 `BGR`（严格复刻 PaddleX 在 OpenCV 原生 BGR 上逐通道归一化的行为）；实测本任务判定结构朝向而非颜色，**BGR / RGB 结论一致**
  - 输出名 `fetch_name_0` 是 Paddle2ONNX 自动命名，**不可硬编码**：先按名称提示（`fetch_name_0`/`logits`/`output`/`prob`/`softmax`）匹配，再回落「唯一的 2 维 float 输出」结构判定
  - `uprightBytes` 在方向正常时**原样返回输入字节**（不重编码、零画质损失），实测 `isSameAs` 为真；`rotateIfUpsideDown` 同理返回**入参本身**
- 🔌 `mica-ai-textline-spring-boot-starter`（`mica.ai.textline` 前缀）：`@Bean(destroyMethod = "close")` + `@ConditionalOnMissingBean`；`TextLinePropertiesTest` 覆盖配置绑定与默认值一致性，并通过 `TextLineAutoConfiguration#toConfig` 校验**真实装配链**（已用「删掉一行 `.upsideDownThreshold(...)` 即测试失败」验证过该测试确实有牙）
- 🔐 `mica-ai-captcha` —— ddddocr 通用验证码识别（CRNN + CTC）：`CaptchaEngine` 提供「只要文本」（`recognize*`）与「带置信度」（`recognizeDetailed*` → `CaptchaResult`）两组能力，支持字节 / base64 / 文件路径三种入参
  - 模型 `ddddocr.onnx` **12.98 MB** + `charset.txt`（MIT，[sml2h3/ddddocr](https://github.com/sml2h3/ddddocr)），**随仓库分发但不打包进 jar** —— 走**外置配置**（`model-path` / `charset-path` 必填，缺任一项启动即 fail-fast）
  - I/O 实测（2026-10-22）：输入 `input1 [1,1,64,W]` float32；输出 `387` **运行时**形状 `[23,1,8210]` float32 **原始 logits**（未 softmax）
  - ⚠️ **输出节点的声明形状是错的**：ONNX 元信息写 `[1, seqlen]`，运行时实际是 `[seqlen,1,num_classes]`（该模型为动态量化版，`DynamicQuantizeLinear` + `ConvInteger`）。因此**不读声明形状**，一律按运行时数组维度归一化，兼容 `[seq][1][cls]` / `[1][seq][cls]` / `[seq][cls]` 三种布局
  - ⚠️ **字符集是索引映射表，刻意不去重**：8209 个字符 + 1 个 blank = 8210 类，与模型输出维度严格相等；去重会让后续索引整体错位、识别结果变乱码。字符集大小与模型类别数不一致时**首次推理即抛异常**，而不是打 warning 后输出乱码
  - 预处理与 ddddocr Python 原版严格对齐：等比缩放到高 64（宽 = `(int)(w*64/h)`）→ 灰度化（`0.299R+0.587G+0.114B`，同 PIL `convert('L')`）→ 归一化
  - 归一化 `DIV_255`（默认）与 `MEAN_0_5`（对齐 Python 原版）**实测等价**：同一张样例图解码结果同为 `SHTP`，平均置信度 0.99960 vs 0.99943 —— 动态量化模型按实际 min/max 量化，对输入绝对尺度不敏感
  - 核心模块**零 Spring、零 OpenCV 原生库**，只用 JDK 的 `javax.imageio` / `java.awt`
- 🔌 `mica-ai-captcha-spring-boot-starter`（`mica.ai.captcha` 前缀）：`@Bean(destroyMethod = "close")` + `@ConditionalOnMissingBean`；`CaptchaPropertiesTest` 覆盖配置绑定与默认值一致性，并通过 `CaptchaAutoConfiguration#toConfig` 校验**真实装配链**

### 🔧 模型可插拔

- **切换 U²-Net 族模型无需改 Java 代码**：`u2net`（168MB，通用显著性完整版）与 `u2net_human_seg`（168MB，人体分割）经实测与 `u2netp` **契约完全一致**（同 `input.1 [1,3,320,320]` 输入、7 个 `[1,1,320,320]` 输出、同名 `1959`..`1965`、同归一化），仅需改 `model-path`
- 两个 168MB 模型按 AGENTS.md §6.2 **不入库**（超 50MB），由使用者自行下载后指向本地路径；集成测试支持 `-Dmica.ai.matting.externalModel=<path>` 用外置模型跑同一套断言（不传则该项自动跳过）
- ⚠️ **实测纠正一条误导性线索**：本机 `u2netp.onnx` 的 `sha256` 与 HuggingFace `BritishWerewolf/U-2-Net-Human-Seg` 的 onnx **逐字节相同**，但行为实测显示其贴近**通用显著性 `u2net`**（静物图 MAE `0.0009`）而非 `human_seg`（MAE `0.0400`，差 44 倍）；对「无人图」的保守度 `u2netp` 1.54× vs `human_seg` 2.15×。新增 `model-tools/matting/scripts/probe_model_identity.py` 用于多模型行为对照 —— **权重语义须看行为，不能只看文件名或哈希**

- **切换 PP-LCNet 文本行方向模型同样无需改 Java 代码**：轻量版 `PP-LCNet_x0_25_textline_ori`（约 0.96MB，未入库）与内置 `x1_0` 版 I/O 契约一致（同 `x [N,3,80,160]` 输入、同 `[N,2]` 输出、同归一化、同类别语义），仅需改 `model-path`
  - 新增 `model-tools/textline/scripts/probe_contract.py`：只读契约探针，打印 I/O 签名与 `sha256`，并核验**类别语义**（索引 0 = `0_degree`）、**通道顺序敏感性**（BGR vs RGB）、**退化输入鲁棒性**（缩小 / 模糊 / JPEG q30）—— 换导出 / 排查判定异常时先跑它

- **切换验证码模型无需改 Java 代码**：凡「CRNN + CTC、输出类别数与字符集一一对应」的 ONNX，都只需改 `model-path` + `charset-path`；契约差异（输入高度、归一化方式）已显式化为 `input-height` / `normalization` / `interpolation` 配置项
  - ⚠️ **模型与字符集必须成对**：字符集类别数与模型输出类别数不一致时模块直接抛异常
  - 集成测试支持 `-Dmica.ai.captcha.externalModel=<path>` + `-Dmica.ai.captcha.externalCharset=<path>` 用外置模型跑同一套断言（不传则该项自动跳过）

### 🧪 测试

- `MattingIntegrationTest`：15 项真模型集成测试，覆盖 I/O 契约（1 输入 / 7 输出 / 320 边长）、掩码尺寸回填（含 640×120 极端长宽比，防 OpenCV `Size(宽,高)` 写反）、alpha 语义、min-max 边界、BGRA/纯色底/二值三种输出形态、缺文件与空输入兜底、`output-select` 策略实际生效（`D0` 在数字命名导出上必须快速失败）、外置模型可加载
- `TextLineIntegrationTest`：16 项真模型集成测试，覆盖 I/O 契约（1 输入 / 160×80 / 2 类）、**宽高写反必须快速失败**、类别索引语义（索引 1 = 180°，写反即「把正的转成倒的」）、前景极性无影响、窄长行（700×60，宽高比 11.7:1）仍判定正确、**真实数据置信度区间断言**（`isBetween(0.55, 0.72)`，而非照抄合成图的 0.7311）、通道顺序不改变结论、转正后复检闭环、`uprightBytes` 在方向正常时零拷贝返回（`isSameAs`）、阈值确实生效（阈值 1.0 时不判倒置）、路径入参与缺失文件兜底、null / 空图返回 null、外置模型可加载
- `CaptchaIntegrationTest`：6 项真模型集成测试，覆盖 **I/O 契约**（1 输入 / 高 64 / 8210 类）、**CTC blank 索引**（索引 0 必须是 blank，否则每个字符都被重复输出）、**字符集与模型类别数对齐**、识别文本与置信度区间（样例图 `SHTP`，平均置信度 > 0.9）、base64 入参与字节入参结果一致、**两种归一化解码结果一致**、输入高度不匹配必须快速失败；另有 `CaptchaImageUtilsTest`（10 项，含「字符集刻意不去重」守卫）与 `CaptchaConfigTest`（6 项）

### 🐛 修复

- **Java 8 CI 挂 `UnsatisfiedLinkError: Native Library ... already loaded in another classloader`**：`matting` / `textline` / `layout` 三个集成测试原先用 `nu.pattern.OpenCV.loadShared()` 加载原生库。该方法在 **Java 8** 会把解压目录写进**全局** `ClassLoader.usr_paths`，而 Surefire `forkCount=0` 让全仓测试共用同一个 JVM、每个模块各有一个 ClassLoader —— 于是第二个 `loadShared()` 调用者（`matting`）通过 `System.loadLibrary` 解析到**同一个** `.so` 文件，被 JVM 的全局 native 注册表拒绝（Java 12+ 因 `loadShared()` 内部回退到 `loadLocally()` 而侥幸不暴露）。三处统一改为 `loadLocally()`（每次解压到独立临时目录，`face` / `plate` 原本就是此写法），Java 8 / 17 / 21 三个 CI job 均可通过

---

## [1.0.0] - 2026-09-19

🎉 **首个正式版发布** —— mica-ai 1.0.0 正式发布，提供四个可商用、零 Python、纯 ONNX Runtime 的 Java 8+ AI 能力：

### ✨ 新增能力

- 🎭 `mica-ai-face` —— OpenCV Zoo 人脸识别：YuNet 检测（640×640 BGR anchor-free + 5 关键点）+ SFace 128d Embedding（L2 归一化）+ MiniFASNetV2 活体（real/print/replay 三分类）+ 头像提取（自动摆正 / 分块兜底 / 残角精修）+ 证件卡片提取（掩膜 + 四边形拟合 + 透视矫正 + USM/CLAHE）
- 📄 `mica-ai-filetype` —— Google Magika `standard_v3_3` Java 复刻，214 类文件类型识别；包含 HIGH_CONFIDENCE / MEDIUM_CONFIDENCE / BEST_GUESS 三种预测模式
- 🚗 `mica-ai-plate` —— HyperLPR3 v20230229 中国车牌识别：检测（320/640）+ CRNN 字符识别（77 token CTC）+ 颜色分类（黄/蓝/绿）+ 10 类判型（含港澳 / 学 / WJ 等规则）
- 📐 `mica-ai-layout` —— PaddleOCR PP-DocLayoutV3 文档版面分析（25 类 + V3 reading order）；模型 125MB 不随仓库分发，需本地放模型

### 🔌 Spring Boot Starter

- `mica-ai-face-spring-boot-starter`（`mica.ai.face` 前缀）
- `mica-ai-filetype-spring-boot-starter`（`mica.ai.filetype` 前缀）
- `mica-ai-plate-spring-boot-starter`（`mica.ai.plate` 前缀）
- `mica-ai-layout-spring-boot-starter`（`mica.ai.layout` 前缀）

全部基于 `mica-auto` 生成 `META-INF/spring.factories` / `AutoConfiguration.imports`，零配置即可注入引擎 Bean，`@ConditionalOnMissingBean` 支持自定义实现替换。

### 🧱 基础模块

- `mica-ai-common` —— 跨能力共享基础设施：`OnnxModelSession`（含 `classpath:` 前缀资源解析）、`OrtSessionFactory`（统一构造 OrtSessionOptions）、`OrtProviders`（CPU/CoreML/CUDA 自动选择与回退）、`MicaAiException` / `ErrorCode` 统一异常体系

### 📦 模型与构建

- 模型资产 `model-tools/` 全部直接入库（YuNet + SFace + MiniFASNetV2 + Magika standard_v3_3 + HyperLPR3 v20230229）
- 唯一例外：PP-DocLayoutV3 模型 125MB 超出「<50MB 入库」约定，已在 `.gitignore` 显式排除；`LayoutIntegrationTest` 在模型缺失时用 `Assumptions` 整类跳过
- Maven 顶层 `${revision}=1.0.0`，JDK 8+ / Spring Boot 2.7.x / ONNX Runtime 1.18.0 / OpenCV 4.9.0（openpnp）

### ✅ License 一句话

代码 Apache-2.0；所有依赖模型 **全部可商用**：YuNet + SFace（Apache-2.0）、MiniFASNetV2（MIT）、Magika `standard_v3_3`（Apache-2.0）、HyperLPR3 v20230229（Apache-2.0）、PP-DocLayoutV3（Apache-2.0）。

---

## 历史

### [2026.06.01] - 2026-09-15

集成开发期快照：

- `mica-ai-face` 主线能力就位（YuNet + SFace + MiniFASNetV2 + 头像 / 卡片）
- `mica-ai-filetype` 完成 Magika 复刻
- `mica-ai-face-spring-boot-starter` / `mica-ai-filetype-spring-boot-starter` 自动装配落地
- `mica-ai-common` 抽出 ONNX 通用基础设施 + `MicaAiException`
- 移除 `model-tools/` Python 工具链（模型已直接入库）
- 移除 `javax.annotation` 依赖，统一 ONNX 配置到 `mica-ai-common`