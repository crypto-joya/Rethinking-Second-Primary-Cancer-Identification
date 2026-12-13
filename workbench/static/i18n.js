'use strict';

const english = Object.fromEntries(`
SPC · 临床文本研究工作台|SPC · Clinical Text Research Workbench
SPC工作台|SPC Workbench
研究空间|Research workspace
病例分析|Case analysis
历史批次|Batch history
使用说明|Help
在你的电脑上运行|Runs on your computer
临床文本与推理结果|Clinical text and results
保存在本机|stay on this computer
研究工具|Research tools
SPC识别|SPC identification
使用指南 ↗|User guide ↗
从完整病程，到可复核的结论|Review conclusions against the full clinical record
。|.
导入纵向临床记录，使用本地模型批量识别第二原发癌，并回到原文核对证据。|Import longitudinal clinical records, identify second primary cancers with a local model, and review the source evidence.
检查本地环境|Checking local environment
导入病例|Import cases
点击选择，或拖入病例文件|Choose or drop a case file
每行一位患者 · 完整病历放在同一个单元格|One patient per row. Keep the full record in one cell.
选择文件|Choose file
默认列名：|Default columns:
下载模板 ↓|Download template ↓
查看交互演示 ↗|Open demo ↗
患者编号列|Patient ID column
纵向文本列|Longitudinal text column
工作表|Worksheet
校验并导入|Validate and import
配置分析|Analysis settings
↻ 刷新模型|↻ Refresh models
本机Ollama连接地址|Local Ollama address
正在检测本地模型…|Checking local models…
自动读取该Ollama服务中的模型，无需把模型文件复制到工作台。未出现在列表中请核对|Models are loaded from Ollama. For missing models, check
推理配置|Inference configuration
本地推理模型|Local inference model
正在检测Ollama…|Checking Ollama…
运行参数|Run parameters
温度 · 上下文 · 输出长度|Temperature · Context · Output length
上下文 token|Context tokens
输出预留 token|Reserved output tokens
单次超时 / 秒|Request timeout / seconds
恢复默认参数|Restore defaults
上下文留空时按阶段模型使用默认值。DeepSeek-R1 32B 默认 131,072。容量核算包含案例内容与输出预留。|Leave context blank to use the model default. DeepSeek-R1 32B defaults to 131,072. Capacity checks include reference cards and reserved output.
案例库|Case library
可选 · 本批次|Optional for this batch
使用本机案例库（当前已保存的版本）|Use the saved local case library
查看 / 管理案例库|View / manage case library
先导入病例，并选择本地模型|Import cases and select a local model
开始分析|Start analysis
病例结果|Case results
暂停批次|Pause batch
继续批次|Resume batch
↓ 导出CSV|↓ Export CSV
完整记录|Full audit record
等待开始|Ready to start
病例总数|Total cases
非SPC|Non-SPC
非 SPC|Non-SPC
包括引用未完成、模型要求复核和推理失败，不是纯技术失败数|Includes incomplete citations, model review requests and inference failures.
需人工核查|Needs manual review
搜索患者编号或判断理由|Search patient IDs or reasons
搜索病例|Search cases
筛选结果|Filter results
全部病例|All cases
待复核|Needs review
推理失败 / 引用未完成|Inference failed / incomplete citations
患者编号|Patient ID
SPC结论 / 类型|SPC conclusion / type
证据来源|Evidence grade
原文 / 输入字符数|Source / submitted characters
输入完整性|Input completeness
判断理由|Reason
让每个结论都有迹可循|Review each case and its source text
导入病例后，在这里查看逐例结果。|Import cases to view individual results here.
点击证据来源，原文将滚动到对应位置。|Select an evidence grade to jump to the relevant text.
临床原文与证据|Source text and evidence
等待选择|Select a case
纵向临床文本|Longitudinal clinical text
结论与事件|Conclusion and events
运行与输入核验|Run and Input Verification
选择左侧病例，查看完整病程。|Select a case to open the full clinical record.
原文引用|Source excerpts
失败病例单独记录，不计作非SPC · 原始文本始终保留|Failures are recorded separately from non-SPC results. Source text is retained.
关闭说明|Close guide
开始之前，准备好这三件事。|Before you start
一份按患者整理的病历文件、一个本地模型，以及适合模型的运行环境。|Prepare a patient-level clinical record file and an Ollama model that fits your hardware.
文件与纵向文本|Files and longitudinal text
支持CSV（UTF-8、GBK及带BOM的UTF-16/32）和XLSX。默认两列：|CSV (UTF-8, GBK, and UTF-16/32 with BOM) and XLSX are supported. Default columns:
。每位患者一行，编号唯一且非空，完整病历放在一个单元格内；也可在导入后映射其他列名。|. Use one row per patient, a unique nonempty ID and one cell for the full record. You can map other columns during import.
按日期顺序整理，保留病理、影像、既往肿瘤史、治疗过程及“考虑”“未见”等原始表述。请使用脱敏编号。Excel单元格存在字符上限，超长病历优先使用CSV。|Keep records in date order and retain pathology, imaging, cancer history, treatment and wording that signals uncertainty or negation. Use de-identified IDs. Prefer CSV for records that exceed Excel's cell limit.
下载CSV示例 ↓|Download sample CSV ↓
下载XLSX示例 ↓|Download sample XLSX ↓
软件与模型|Software and models
先安装并启动Ollama，再下载本地文本生成模型，例如通过终端执行|Install and start Ollama, then download a local text model. For example, run
。请按电脑资源选择模型。本程序连接默认的|. Choose a model that fits your hardware. The default address is
，自动读取Ollama已有模型，不自动下载大文件。无需复制模型到工作台目录。|. Workbench reads installed models from Ollama. Model files can stay where Ollama manages them.
首次连接：①打开Ollama应用，或在终端运行|Start Ollama or run
；②运行|, then run
确认模型已下载；③在工作台点击“刷新模型”。默认地址不同，可在“本机Ollama连接地址”中修改。检测详情会显示所有模型及不能选择的原因。|to check installed models. Click Refresh models in Workbench. You can change the local Ollama address and inspect model compatibility.
Gemma4等新模型使用Ollama原生模板连接，要求Ollama 0.40.16+。有些新模型仍需要适配；“已下载”和“当前版本可调用”会分别显示。直接下载的GGUF或safetensors文件还需按Ollama说明导入。|Native templates for models such as Gemma 4 require Ollama 0.40.16 or later. The model list distinguishes installation from compatibility. Import standalone GGUF or safetensors files into Ollama first.
当前为源码版，需要Python 3.10+。XLSX读取另需openpyxl；CSV和界面使用Python标准库，无需安装前端工具。以后如制作独立安装包，可随程序附带Python环境。|This source distribution requires Python 3.10 or later. XLSX support requires openpyxl. CSV and the interface use the Python standard library.
正在检查环境…|Checking environment…
配置与结果含义|Settings and results
首版面向Apple芯片Mac。macOS 14+是Ollama当前的系统要求。16GB可试用小型量化模型，32GB优先考虑14B，64GB及以上更适合32B及长病历；这些是初步建议，并非已验证的最低配置，实际取决于量化和上下文长度。|This release targets Apple silicon Macs. Memory needs depend on quantization and context length. Start with small quantized models on 16 GB, consider 14B on 32 GB, and use 64 GB or more for larger models and long records.
程序分别显示原始字符数、实际发送字符数、各阶段token用量及是否完整读取。超出容量会阻止该阶段，不自动截断。保守容量预检与精确token核验会分别标注。Gemma4等原生模板模型会显示“无法核验”，表示完整原文已发送但实际输入未精确核对；不能将其理解为已确认未截断。|Review source and submitted character counts, stage token counts, and input completeness. Requests exceeding capacity are blocked. Native templates may leave input completeness unverified.
A/B/C表示诊断证据来源，不代表SPC结论的确定性。蓝色原文引用由工作台从病历定位，供人工核对。|A/B/C describe the source of diagnostic evidence. Blue excerpts are selected from the clinical record for manual review.
新批次使用 C3。勾选使用本机案例库时，同时开启判定前原发肿瘤盘点。|New batches use C3. Enabling the local case library also enables a pre-classification review of primary tumors.
下次启动不再显示|Do not show on startup
进入工作台 →|Enter Workbench →
结果按批次保存在本机。关闭页面后，后台仍会继续运行；关闭程序后可恢复未完成病例。|Batches are saved locally. Closing this page leaves the batch running. You can resume unfinished cases after restarting.
查看已删除批次|View deleted batches
返回历史批次|Back to batch history
刷新列表|Refresh list
删除先移入本机已删除区，可恢复；在已删除区可将单批次移到系统废纸篓，移出后不能在工作台中恢复。若移动失败，可点“显示文件夹位置”，手动将选中的批次文件夹移到废纸篓，再刷新列表。已入库案例保留。|Deleted batches can be restored from this list until moved to Trash. If moving fails, reveal the folder and move it in Finder, then refresh the list. Saved case cards are retained.
批次文件夹位置|Batch folder location
完整文件夹路径|Full folder path
复制路径|Copy path
手动前往：打开访达 → 按 Command+Shift+G → 粘贴路径 → 回车。确认进入的是该批次文件夹后，按 Command+↑ 回到上一层，再将该批次文件夹移到废纸篓。完成后回这里点击“刷新列表”。|In Finder, press Command+Shift+G, paste the path and press Return. Check the folder, go up one level with Command+Up, and move the batch folder to Trash. Refresh this list afterward.
人工复核|Manual review
关闭复核|Close review
原文标注类别|Annotation category
诊断依据|Diagnostic support
独立性依据|Support for independent origin
其他线索|Other evidence
标注选中文字|Annotate selection
在下方原文选中文字，再点标注。|Select source text below, then annotate it.
可选中标注的原文|Selectable source text
本次标注列表|Current annotations
最终结论|Final conclusion
请选择|Select an option
SPC 类型|SPC type
时序未定|Timing undetermined
异时性|Metachronous
同时性|Synchronous
时间不确定|Timing undetermined
证据等级|Evidence grade
待核定|Not yet graded
加入案例库，供后续批次参考|Add to the case library for future batches
关联经验|Link a reference card
新增经验|New reference card
检索关键词（用逗号隔开）|Keywords (comma-separated)
共同线索（逗号分隔）|Co-occurring clues (comma-separated)
检索范围|Search scope
同一记录，相距180字以内|Same record, within 180 characters
全程病历|Full clinical record
可复用的纠错要点|Reusable review guidance
保存人工复核|Save manual review
修改后从新批次开始使用；已有批次按当时的案例内容保留。|Changes apply to new batches. Prior batches retain their saved cards.
搜索案例、病例编号或关键词|Search cards, case IDs or keywords
搜索案例|Search cards
新增案例|Add card
刷新|Refresh
案例详情|Card details
案例编号|Card ID
经验标题|Card title
匹配范围|Match scope
同一日期记录，相距180字以内|Same dated record, within 180 characters
来源病例编号|Source case ID
检索关键词（用逗号分隔）|Keywords (comma-separated)
复核摘要（仅供医生追溯）|Review summary (for clinician reference)
参考处理方式 / 判定边界|Review guidance / decision boundaries
保存案例|Save card
删除案例|Delete card
查看原病例|Open source case
导出 CSV|Export CSV
取消|Cancel
文件名|Filename
下载 CSV|Download CSV
请输入有效文件名。|Enter a valid filename.
正在分析|Running
本例结束后暂停|Pausing after this case
已暂停|Paused
可继续|Ready to resume
已完成|Completed
正在顺序处理病例|Processing cases in order
{0}例已就绪|{0} cases ready
等待运行|Pending
未发送|Not submitted
无法核验|Unverified
无法核验 · 仅容量预检|Unverified · Capacity check only
是 · 已精确核验|Yes · Exact verification
是 · 本地规则已处理完整病历|Yes · Full record processed by local rules
否 · 已截断|No · Truncated
部分病程已发送 · 流程未完成|Partial record submitted · Workflow incomplete
证据目录表示 · 非逐字全文|Evidence catalog representation
是否已核验完整输入。|Whether the complete input was verified.
是|Yes
否|No
完整病历判断|Full-record classification
模型|Model
本阶段推理耗时|Stage inference time
原始病历字符数|Source characters
已发送病历字符数|Submitted record characters
本例总耗时|Case runtime
累计推理耗时（含重试）|Total inference time (including retries)
本阶段原文字符数|Source characters in this stage
提示词字符数|Prompt characters
输入token（服务端）|Input tokens (server)
容量计数（精确BPE）|Capacity count (exact BPE)
容量估算（含模板预留）|Estimated capacity (including template)
容量计数（保守上界）|Capacity upper bound
后端自动起始token|Automatic start tokens
上下文 / 输出预留|Context / reserved output
是否发送|Submitted
输入精确核验|Exact input verification
通过|Passed
未精确核验|Not exactly verified
输出是否达到长度上限|Output limit reached
参考案例条目|Reference cards
已核对分词器|Verified tokenizer
尚未运行|Pending
没有原文。|No source text.
没有符合筛选条件的病例|No cases match this filter
运行失败|Run failed
结论冲突|Conflicting conclusion
模型结论|Model conclusion
复核未完成，保留初判|Review incomplete · Initial decision retained
等级未评定|Grade unavailable
提取未完成|Extraction incomplete
引用未完成|Citations incomplete
人工已复核|Manually reviewed
按理由对齐|Aligned with model rationale
无法评定|Unrated
编辑人工复核|Edit manual review
开始人工复核|Start manual review
原始模型输出|Original model output
原始规则输出|Original rule output
按时间记录的肿瘤事件|Tumor events over time
肿瘤汇总 / 提取事件|Tumor summary / extracted events
肿瘤关系|Tumor relationships
脚本返回的证据 · 点击返回原文|Model citations · Jump to source
既往癌史线索|Prior cancer history
原位癌／上皮内瘤变线索|In situ / intraepithelial neoplasia
肿瘤诊断线索|Tumor diagnosis
肿瘤相关线索|Tumor-related mention
诊断证据|Diagnostic evidence
独立性证据|Evidence of independent origin
判定依据|Decision evidence
提取证据|Extracted evidence
原文证据|Source evidence
含家族／亲属史|Family history
含既往史|Past medical history
含疑似／待排表述|Suspected / to be ruled out
含否认／排除表述|Negated / ruled out
含转移表述|Mentions metastasis
含复发表述|Mentions recurrence
含术后病史|Postoperative history
没有已删除的批次。|No deleted batches.
还没有批量运行记录。|No batches yet.
已删除|Deleted
恢复批次|Restore batch
移到废纸篓|Move to Trash
显示文件夹位置|Show folder location
打开批次 →|Open batch →
删除|Delete
请先暂停，待当前病例结束后删除|Pause and wait for the current case to finish before deleting.
移入已删除批次，可恢复|Move to deleted batches. Can be restored.
将该批次移出工作台，送入系统废纸篓|Remove this batch from Workbench and move it to Trash.
显示完整路径，同时尝试在访达中选中该批次|Show the full folder path and try to select it in Finder.
批次已恢复到历史列表。|Batch restored to history.
内置案例|Built-in card
人工复核入库|Manual review
本机新增|Local card
文件导入|Imported card
案例|Card
查看 / 编辑案例|View / edit card
保存后自动生成|Generated on save
医生标注理由|Clinician annotation rationale
案例库为空，可点击新增案例。|The library is empty. Select Add card to begin.
没有符合条件的案例。|No matching cards.
案例已保存，将用于新批次。|Card saved for future batches.
案例已从案例库移除。|Card removed from the library.
从案例库删除当前案例？新批次将不再检索它，历史批次保存的内容会保留。|Delete this card from the library? Its saved copies in prior batches are retained.
案例不存在。|Card unavailable.
请选择本地模型以翻译案例。|Select a local model to translate the card.
翻译此案例|Translate this card
正在用本机模型翻译案例…|Translating this card with the local model…
本机模型译文 · 切换中文可编辑原卡。|Local model translation · Switch to Chinese to edit the source card.
案例译文未完成，正在显示原文。|Translation unavailable. Showing the original card.
操作失败|Operation failed
正在读取文件…|Reading file…
请选择CSV或XLSX文件。|Choose a CSV or XLSX file.
病例已导入，原始文本完整保留。|Cases imported with their original text.
正在连接本地Ollama|Connecting to local Ollama
本地Ollama已连接 · {0}个可用模型|Local Ollama connected · {0} available models
Ollama未连接|Ollama disconnected
请先启动Ollama|Start Ollama first
没有已适配的本地模型|No compatible local models
连接地址已修改，请点击“刷新模型”重新检测。|Address changed. Select Refresh models to reconnect.
待适配|Needs adaptation
已适配|Compatible
可选择|Available
不可选择|Unavailable
未连接：{0}|Disconnected: {0}
先打开Ollama应用或运行 ollama serve。然后用 ollama list 核对已下载模型，并确认终端和工作台连接的是同一个Ollama地址。|Start Ollama or run ollama serve, then use ollama list to check installed models. Verify that your terminal and Workbench use the same Ollama address.
发现{0}行病例 · {1}KB|Found {0} case rows · {1} KB
✓ {0}例校验通过|✓ {0} cases validated
· 合计{0}字符|· {0} total characters
{0}例|{0} cases
第{0}例 ·|Case {0} ·
Ollama {0} · {1} · 检测到{2}个模型，{3}个可选择。|Ollama {0} · {1} · {2} models found, {3} available.
环境检查：Ollama {0}已连接，发现{1}个本地模型，其中{2}个已适配。Python {3}；XLSX支持{4}。|Ollama {0} connected. {1} local models found, {2} compatible. Python {3}. XLSX support: {4}.
环境检查：{0}未连接。请打开Ollama应用或运行ollama serve，再点击“刷新模型”。|Disconnected from {0}. Start Ollama or run ollama serve, then select Refresh models.
已就绪|ready
需安装openpyxl|requires openpyxl
完整成功|Succeeded
案例卡复核未完成|Card review incomplete
推理失败|Inference failures
证据来源 {0}|Evidence grade {0}
{0}字符|{0} characters
E1 · 原版提示词|E1 · Original prompt
整句信息未核验|Full sentence unverified
类型字段矛盾 · 待复核|Conflicting type field · Needs review
疑似诊断|Suspected diagnosis
明确恶性诊断|Established malignancy
原位癌 / HGIN|In situ / HGIN
良性|Benign
性质未定|Undetermined
已排除|Ruled out
原发|Primary
复发|Recurrence
转移|Metastasis
直接侵犯|Direct invasion
关系未定|Relationship undetermined
模型未提供理由，原始判定保留；需核查是否遗漏诊断|Model returned no rationale. Review potential missed diagnoses.
模型报阳性但未选择第二原发病灶，先展示模型结论并标记结论冲突，待复核|Model predicted SPC without selecting a second primary. Review the conflict.
肿瘤编号或显式关系结构已恢复；原始输出及恢复日志保留|Tumor IDs or relation structure recovered. See the raw output and recovery log.
辅助时间事件引用的编号未出现在肿瘤汇总，事件保留，未猜测补齐|An event cites an ID missing from the tumor summary. The event is retained.
SPC判断与类型字段矛盾；原始值保留，时间类型待复核|SPC conclusion and type conflict. Review the original values and timing.
步骤校验触发重试，已保留各次输出，请核对重试后的事件|Validation triggered a retry. Review the outputs and recovered events.
核对既往恶性肿瘤是否被遗漏|Check for omitted cancer history.
核对交界部、术后吻合口与病灶身份|Check junctional and postoperative anastomotic lesions.
核对血液系统恶性肿瘤|Check for hematologic malignancies.
SPC结论与时间类型不一致|SPC conclusion conflicts with timing type.
索引食管肿瘤缺失或尚未关联|Index esophageal tumor missing or unlinked.
需核对用于判定SPC的两处原发肿瘤|Review both primary tumors used to classify SPC.
非SPC结论仍指定了第二原发肿瘤|Non-SPC conclusion still identifies a second primary.
同一肿瘤被选作两处原发，需复核|The same tumor was selected as both primaries.
输出未识别索引肿瘤，需回查病历|Review the source for the index tumor.
编号已按原脚本规范化，原始响应保留|Identifiers normalized. Raw response retained.
模型要求临床复核|Model requests clinical review.
无日期记录已放在最后处理|Undated records were processed last.
SPC阳性结论缺少已记录的独立原发关系|An SPC conclusion lacks documented independent origin.
诊断日期尚未关联到所引原文|Diagnosis date is unlinked to the cited text.
诊断日期与日期依据不一致|Diagnosis date is inconsistent with its stated basis.
肿瘤关系尚未解决或缺少直接支持|Tumor relationship unresolved or lacks direct support.
肿瘤关系尚未解决或缺少引用支持|Tumor relationship unresolved or lacks cited support.
模型事件顺序与日期顺序不一致|Model events are out of chronological order.
事件与其引用的记录不一致|Event and cited record do not match.
部分证据编号无法匹配原文，未作为已核实引用导出|Unmatched evidence IDs were omitted from the verified citations.
诊断缺少已核实的原文证据|Diagnosis lacks verified source evidence.
事件未引用当前日期记录|Event lacks a citation for the current record date.
日期留空，但日期依据未标为未知|Date is blank and its basis is not marked unknown.
已填写日期，但依据仍标为未知|Date provided with an unknown basis.
代理诊断日期与记录日期不一致|Proxy diagnosis date differs from the record date.
所引原文未支持诊断日期|The cited text does not support the diagnosis date.
病灶合并编号与操作类型不一致|Merge identifiers conflict with the lesion operation.
肿瘤关系引用的编号尚未关联|Tumor relationship cites an unlinked identifier.
肿瘤关系的两端使用了同一编号|Both sides of the relationship use the same identifier.
未触发反馈检查|No feedback checks triggered
检查项已由模型复核解决|Checks resolved by model review
模型结论稳定，仍保留开放检查项|Stable conclusion with open checks
已达到判断轮次上限，仍需复核|Review limit reached · Needs review
Ollama已连接，但模型列表为空。先在终端运行 ollama pull 模型名称，再刷新。已有模型文件也需要先导入Ollama；无需复制到工作台文件夹。|Ollama is connected but has no models. Run ollama pull with a model name or import an existing model, then refresh.
文件超过64MB，请拆分后导入。|Split files larger than 64 MB before importing.
模型报告的等级；引用尚未核实|Model-reported grade · Citations unverified
查看诊断来源及独立性证据|View diagnostic and independence evidence
本例没有可定位的有效原文引用。|No locatable source excerpts for this case.
移除|Remove
请先在复核窗口的原文中选中文字。|First select text in the review window.
请选择原文区域内的文字。|Select text within the source text area.
标注中需要包含文字。|An annotation must contain text.
最多保存50处原文标注。|Save up to 50 source annotations.
已保存人工复核并加入案例库。|Review saved and added to the case library.
已保存人工复核。|Manual review saved.
未命中，采用初判|No matching card · Initial decision retained
卡片不适用，采用初判|Card not applicable · Initial decision retained
复核失败|Review failed
独立复核|Independent review
显式标准＋卡片|Explicit criteria and cards
案例卡|Reference cards
没有有效引用。|No valid citations.
提取重复中止 · SPC 判定仅基于已生成的去重事件，请复核。|Extraction stopped on repetition. Review the conclusion based on the events returned.
已进行有次数上限的技术重试，各次请求与响应均保留；不是Python自动改判。|A bounded technical retry was performed. Requests and responses are retained.
Single call运行时重复检测已触发：同一事件或事件序列重复两轮即停止；最多重试一次。请核查原始输出。|Single-call output stopped after an event or sequence repeated twice. Review the raw output.
本例处理失败，没有SPC结论。|Processing failed. No SPC conclusion is available.
证据等级无法评定|Evidence grade unavailable
证据等级待核定|Evidence grade pending review
结论冲突（模型结论，待复核）|Conflicting conclusion · Model result requires review
模型提示存在不确定性。|The model reported uncertainty.
肿瘤编号恢复记录 · 原始临床判断未改写|Tumor ID recovery log
模型未提供理由；原始分类已保留，这不代表判断正确或不存在其他肿瘤。|The model returned a classification without a rationale.
仅保存复核 / 当前未入库|Review saved / Not in case library
无有效模型结论|No valid model conclusion
流程复核标记|Workflow review flags
其他流程检查项待复核，详见完整记录|Other flags require review. See the full audit record.
诊断日期未明|Diagnosis date unknown
日期未明|Date unknown
引号/空白归一化定位|Matched after quote/whitespace normalization
无法逐字匹配|No exact match
该引用未在原文中逐字匹配，未高亮。|This citation has no exact source match.
尚未运行，运行后显示模型结论与证据。|Run the case to view model conclusions and evidence.
本地规则已处理字符数|Characters processed by local rules
不适用 · 0次模型调用|Not applicable · 0 model calls
推理耗时按每次模型调用开始至返回或报错计算，包含模型加载、输入处理和输出生成；重试计入累计耗时。旧记录优先使用已保存的起止时间，缺少时使用模型返回耗时；未记录的时间显示“—”。|Inference time includes model loading, input processing and generation through the response or error. Retries count toward total time. Missing timings display an em dash.
Timeline按原脚本发送证据目录：同记录重复引用合并，纯空白不进入目录。已发送字符数按目录中可定位的原文片段去重计算；原始病历完整保存。|Timeline sends an evidence catalog. Submitted character counts cover distinct, locatable source excerpts.
字符数按Unicode字符统计，包含空格与换行。H流程第二阶段只读取提取结果；该设计不等于原文截断。|Counts include Unicode characters, spaces and newlines. The second H stage reads extracted results.
规则处理耗时|Rule processing time
本阶段处理字符数|Characters processed in this stage
模型调用次数|Model calls
是否截断|Truncated
否 · 本地完整处理|No · Fully processed locally
相同JSON重复输出|Duplicate JSON objects
JSON外说明文字|Text outside JSON
已保留完整原始响应 · 待核查|Raw response retained · Needs review
引文JSON封装|Quotation JSON formatting
已修复引号转义/闭合，临床文字保留|Quote escaping or closure repaired
提取循环保护|Extraction loop guard
容量不足，已阻止本阶段发送。|This stage was blocked by the context capacity check.
请从历史批次中选择，或导入病例开始分析。|Select a batch or import cases to start.
批次已移入已删除区，可以恢复。|Batch moved to deleted batches. It can be restored.
批次已移到系统废纸篓；已入库案例保留。|Batch moved to Trash. Saved case cards are retained.
请先点击“刷新列表”，获取该批次的文件夹路径。|Refresh the list to retrieve the folder path.
正在请求打开访达；完整路径已显示，可以直接复制。|Opening Finder. The full path is ready to copy.
已发送打开请求。如没有窗口，请复制下方路径，在访达按 Command+Shift+G，粘贴后回车。|Finder request sent. If no window appears, copy the path, press Command+Shift+G in Finder, paste it and press Return.
路径已复制。请切换到访达，按 Command+Shift+G，粘贴路径后回车。|Path copied. Press Command+Shift+G in Finder, paste it and press Return.
请按 Command+C 复制已选中的路径，再到访达按 Command+Shift+G 前往。|Press Command+C to copy the selected path, then use Command+Shift+G in Finder.
查看复核来源|View review source
医生标注理由|Clinician's rationale
已载入虚构演示。结果为预设值，没有调用模型。|Demo loaded with preset results.
E1 · 证据定位版|E1 · Evidence localization
E0 · 原版提示词|E0 · Original prompt
H0 · 原版提示词|H0 · Original prompt
H1 · 原版提示词|H1 · Original prompt
E1 · 原版提示词 · v5r|E1 · Original prompt · v5r
{0}条|{0} cards
待复核：{0}|Review needed: {0}
模型已返回结论，但证据定位未完成：{0}|Model conclusion available. Citation review incomplete: {0}
输出格式待核查：{0}|Output format needs review: {0}
判断完成|Classification complete
准备运行|Preparing to run
完整病历判断_技术重试_1|Full-record classification · Retry 1
完整病历判断_技术重试_2|Full-record classification · Retry 2
格式转换仅限界面显示|Translation is for display only
`.trim().split('\n').map(line=>line.split('|')));

let uiLanguage = 'zh';
try { uiLanguage = localStorage.getItem('spc-language') === 'en' ? 'en' : 'zh'; } catch {}
function t(message, ...args) {
 const key=typeof message==='string'?message.trim():message;
 const translated=uiLanguage==='en'?english[key]:undefined;
 const template=translated ? message.replace(key,()=>translated) : message;
 return args.length ? template.replace(/\{(\d+)\}/g,(_,index)=>args[index]??'') : template;
}
const staticText = new Map(), staticAttrs = [];
function applyLanguage(){
 document.getElementById("guide-example").hidden=uiLanguage==="en";
 document.getElementById("guide-example-en").hidden=uiLanguage!=="en";
 if(!staticText.size){
  const walker=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT);
  while(walker.nextNode()){
   const node=walker.currentNode;
   if(english[node.data.trim()]&&!node.parentElement.closest('script, pre'))staticText.set(node,node.data);
  }
  for(const element of document.querySelectorAll('[title],[placeholder],[aria-label]')){
   for(const name of ['title','placeholder','aria-label']){
    const value=element.getAttribute(name);
    if(value&&english[value])staticAttrs.push([element,name,value]);
   }
  }
 }
 for(const [node,source] of staticText)node.data=t(source);
 for(const [element,name,source] of staticAttrs)element.setAttribute(name,t(source));
 document.documentElement.lang=uiLanguage==='en'?'en':'zh-CN';
 document.title=t('SPC · 临床文本研究工作台');
 for(const id of ['language-switch','library-language-switch'])document.getElementById(id).textContent=uiLanguage==='en'?'中文':'English';
}
