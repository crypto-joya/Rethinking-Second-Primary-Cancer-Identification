'use strict';
const $ = id => document.getElementById(id);
let boot, datasetId, importInfo, importFile, importBase64, currentRun, selectedIndex = null, selectedDetail, pollTimer, environment;
let reviewContext;
const reviewPurposes={diagnosis:'诊断依据',independence:'独立性依据',context:'其他线索'};
let requestCounter = 0, detailCounter = 0, environmentCounter = 0;
let caseLibrary=null,editingCaseId=null,librarySaving=false,historyDeleted=false;
const stateNames = {running:'正在分析',pausing:'本例结束后暂停',paused:'已暂停',interrupted:'可继续',completed:'已完成'};
const typeNames = {0:'',1:'异时性',2:'同时性',3:'时间不确定'};
function displayedType(final){return typeof final.is_spc==='boolean' && final.is_spc !== (final.SPC_type!==0) ? '类型字段矛盾 · 待复核' : typeNames[final.SPC_type]||'';}

const integrityNames = {local_regex_complete:'是 · 本地规则已处理完整病历',pending:'等待运行',not_submitted:'未发送',verified_complete:'是 · 已精确核验',bounded_complete:'无法核验 · 仅容量预检',truncated:'否 · 已截断',catalog_representation:'证据目录表示 · 非逐字全文',partial_coverage:'部分病程已发送 · 流程未完成',unverified:'无法核验'};
const diagnosisNames = {suspected:'疑似诊断',confirmed_malignancy:'明确恶性诊断',in_situ_or_hgin_only:'原位癌 / HGIN',benign:'良性',uncertain:'性质未定',ruled_out:'已排除'};
const tumorNames = {primary:'原发',recurrence:'复发',metastasis:'转移',direct_extension:'直接侵犯',uncertain:'关系未定'};
const reviewNames = {
 model_reason_missing_original_verdict_preserved:'模型未提供理由，原始判定保留；需核查是否遗漏诊断',
 positive_without_selected_second_primary_conflict:'模型报阳性但未选择第二原发病灶，先展示模型结论并标记结论冲突，待复核',
 tumor_identifier_collision_recovered_review:'肿瘤编号或显式关系结构已恢复；原始输出及恢复日志保留',
 supplementary_event_missing_inventory_entry:'辅助时间事件引用的编号未出现在肿瘤汇总，事件保留，未猜测补齐',
 inconsistent_spc_type_review_original_preserved:'SPC判断与类型字段矛盾；原始值保留，时间类型待复核',
 step_validation_retry:'步骤校验触发重试，已保留各次输出，请核对重试后的事件',
 SC_PRIORITY_HISTORY:'核对既往恶性肿瘤是否被遗漏',SC_PRIORITY_JUNCTION:'核对交界部、术后吻合口与病灶身份',SC_PRIORITY_HEMATOLOGIC:'核对血液系统恶性肿瘤',
 inconsistent_spc_type:'SPC结论与时间类型不一致',missing_or_unlinked_index_tumor:'索引食管肿瘤缺失或尚未关联',invalid_clinical_spc_pair:'需核对用于判定SPC的两处原发肿瘤',
 non_spc_with_selected_second_primary:'非SPC结论仍指定了第二原发肿瘤',clinical_inconsistency_same_tumor_selected_as_two_primaries:'同一肿瘤被选作两处原发，需复核',
 no_index_candidate_in_output_review_source_not_proof_of_absence:'输出未识别索引肿瘤，需回查病历',identifier_metadata_normalized_raw_preserved:'编号已按原脚本规范化，原始响应保留',
 clinical_review_requested_by_model:'模型要求临床复核',undated_records_processed_last:'无日期记录已放在最后处理',positive_without_independent_primary_relation_in_memory:'SPC阳性结论缺少已记录的独立原发关系',
 diagnosis_date_not_linked_review_timing:'诊断日期尚未关联到所引原文',date_basis_metadata_inconsistent_review_timing:'诊断日期与日期依据不一致',
 relationship_claim_unresolved_or_missing_direct_support:'肿瘤关系尚未解决或缺少直接支持',relationship_claim_unresolved_or_missing_support:'肿瘤关系尚未解决或缺少引用支持',
 model_event_order_not_chronological_export_sorted:'模型事件顺序与日期顺序不一致',event_source_record_mismatch_review_timeline:'事件与其引用的记录不一致',
 unresolved_source_id_not_exported_as_quote:'部分证据编号无法匹配原文，未作为已核实引用导出',no_verified_diagnosis_evidence:'诊断缺少已核实的原文证据',missing_current_record_evidence:'事件未引用当前日期记录',
 empty_date_with_nonunknown_basis:'日期留空，但日期依据未标为未知',date_with_unknown_basis:'已填写日期，但依据仍标为未知',document_proxy_date_mismatch:'代理诊断日期与记录日期不一致',
 diagnosis_date_not_supported_by_cited_sentence:'所引原文未支持诊断日期',merge_ids_with_nonmerge_action:'病灶合并编号与操作类型不一致',unresolved_relation_reference:'肿瘤关系引用的编号尚未关联',self_relationship_claim:'肿瘤关系的两端使用了同一编号'};
const stopNames = {no_program_trigger:'未触发反馈检查',program_triggers_resolved_by_model:'检查项已由模型复核解决',advisory_stable_with_open_program_checks:'模型结论稳定，仍保留开放检查项',advisory_prediction_budget_exhausted:'已达到判断轮次上限，仍需复核'};
function node(tag,cls,text,verbatim=false){const element=document.createElement(tag);if(cls)element.className=cls;if(text!==undefined)element.textContent=verbatim?text:t(text);return element;}
function clear(el){el.replaceChildren();return el;}
function message(text){$('toast').textContent=t(text);$('toast').classList.remove('hidden');setTimeout(()=>$('toast').classList.add('hidden'),4000);}
function error(text){$('error-banner').textContent=t(text);$('error-banner').classList.toggle('hidden',!text);}
function fmt(number){return number===null||number===undefined?'—':Number(number).toLocaleString(uiLanguage==='en'?'en':'zh-CN');}
async function api(path,body){const options=body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json','X-SPC-Token':boot.token},body:JSON.stringify(body)};const response=await fetch(path,options);const value=await response.json();if(!response.ok)throw Error(t(value.error||'操作失败'));return value;}
async function guarded(action){try{error('');await action();}catch(e){error(e.message);}}
function selectedMethod(){return boot?.methods?.find(m=>m.id==='E1');}
function config(){
 const options={temperature:Number($('temperature').value),seed:Number($('seed').value),num_predict:Number($('num-predict').value)};
 if($('num-ctx').value!=='')options.num_ctx=Number($('num-ctx').value);
 const enabled=$('use-builtin-experience').checked;
 return {method:'E1',model:$('model-select').value,ollama_url:$('ollama-url').value,timeout:Number($('timeout').value),
  staged_card_review:false,patient_inventory:enabled,use_builtin_experience:enabled,python_override:false,options};
}
function showContextDefault(){
 const model=environment?.models?.find(m=>m.name===$('model-select').value);
 $('num-ctx').placeholder=model?.default_context??'32768';
}
function updateReady(){
 const busy=currentRun&&['running','pausing'].includes(currentRun.status);
 $('run-button').disabled=!importInfo||busy||librarySaving||!$('model-select').value||!environment?.connected||!!environment?.external_job;
 $('run-hint').textContent=busy?t('正在顺序处理病例'):importInfo?t('{0}例已就绪',fmt(importInfo.total)):t('先导入病例，并选择本地模型');
}
async function refreshEnvironment(){
 const ticket=++environmentCounter;
 const address=$('ollama-url').value.trim().replace(/\/+$/,'');
 environment={connected:false,models:[]};updateReady();
 const previous=$('model-select').value;
 $('environment').classList.remove('offline');clear($('environment')).append(node('i'),document.createTextNode(t(' 正在连接本地Ollama')));
 const result=await api('/api/environment?url='+encodeURIComponent(address));
 if(ticket!==environmentCounter)return;
 environment=result;
 clear($('model-select'));
 if(environment.connected){
  for(const model of environment.models){const label=`${model.name} · ${(model.size/1024**3).toFixed(1)}GB${model.supported===false?' · 待适配':''}`;const option=new Option(label,model.name);option.disabled=model.supported===false;option.title=t(model.support_note||'');$('model-select').append(option);}
  const usable=environment.models.filter(m=>m.supported!==false);
  if(usable.some(m=>m.name===previous))$('model-select').value=previous;
  else if(usable.some(m=>m.name==='deepseek-r1:32b'))$('model-select').value='deepseek-r1:32b';
  else if(usable.length)$('model-select').value=usable[0].name;
  else{$('model-select').append(new Option(t('没有已适配的本地模型'),''));$('model-select').value='';}
  try{localStorage.setItem('spc-ollama-url',address);}catch{}
  clear($('environment')).append(node('i'),document.createTextNode(t(' 本地Ollama已连接 · {0}个可用模型',usable.length)));
  $('guide-environment').textContent=t('环境检查：Ollama {0}已连接，发现{1}个本地模型，其中{2}个已适配。Python {3}；XLSX支持{4}。',environment.version,environment.models.length,usable.length,boot.python,t(boot.xlsx_available?'已就绪':'需安装openpyxl'));
 }else{ $('environment').classList.add('offline');clear($('environment')).append(node('i'),document.createTextNode(t(' Ollama未连接')));$('model-select').append(new Option(t('请先启动Ollama'),''));$('guide-environment').textContent=t('环境检查：{0}未连接。请打开Ollama应用或运行ollama serve，再点击“刷新模型”。',address); }
 renderModelConnection();showContextDefault();
 $('external-warning').textContent=environment.external_job||'';$('external-warning').classList.toggle('hidden',!environment.external_job);updateReady();
}
function invalidateConnection(){environmentCounter++;environment={connected:false,models:[]};$('model-connection-summary').textContent=t('连接地址已修改，请点击“刷新模型”重新检测。');updateReady();}
function renderModelConnection(){
 const status=$('model-connection-summary'),list=clear($('model-connection-list'));
 const address=environment.server_url||$('ollama-url').value;
 if(!environment.connected){status.textContent=t('未连接：{0}',address)+' · '+t(environment.error||'');list.append(node('p','','先打开Ollama应用或运行 ollama serve。然后用 ollama list 核对已下载模型，并确认终端和工作台连接的是同一个Ollama地址。'));return;}
 const models=environment.models||[],usable=models.filter(m=>m.supported!==false);
 status.textContent=t('Ollama {0} · {1} · 检测到{2}个模型，{3}个可选择。',environment.version,address,models.length,usable.length);
 if(!models.length)list.append(node('p','','Ollama已连接，但模型列表为空。先在终端运行 ollama pull 模型名称，再刷新。已有模型文件也需要先导入Ollama；无需复制到工作台文件夹。'));
 for(const model of models){const row=node('div','model-connection-item');row.append(node('strong','',model.name),node('span',model.supported===false?'warning-text':'',`${t(model.supported===false?'不可选择':'可选择')} · ${t(model.support_note||'已适配')}`));list.append(row);}
}
async function fileToBase64(file){const data=new Uint8Array(await file.arrayBuffer());let binary='';for(let i=0;i<data.length;i+=32768)binary+=String.fromCharCode(...data.subarray(i,i+32768));return btoa(binary);}
function invalidateImport(){requestCounter++;importInfo=null;$('import-summary').classList.add('hidden');updateReady();}
async function importPreview(file,sheet){
 invalidateImport();
 const ticket=requestCounter;
 if(file.size>64*1024*1024)throw Error('文件超过64MB，请拆分后导入。');
 if(!/\.(csv|xlsx)$/i.test(file.name))throw Error('请选择CSV或XLSX文件。');
 importInfo=null;updateReady();$('file-label').textContent=t('正在读取文件…');
 if(importFile!==file){importBase64=await fileToBase64(file);importFile=file;}
 const result=await api('/api/import/preview',{filename:file.name,data:importBase64,sheet});if(ticket!==requestCounter)return;datasetId=result.dataset_id;
 $('file-label').textContent=file.name;$('file-subtitle').textContent=t('发现{0}行病例 · {1}KB',fmt(result.total),(file.size/1024).toFixed(1));
 for(const id of ['id-column','text-column']){clear($(id));for(const header of result.headers)$(id).append(new Option(header,header));}
 $('id-column').value=result.headers.includes('patient_id')?'patient_id':result.headers[0];$('text-column').value=result.headers.includes('timeline_text')?'timeline_text':result.headers[1]||result.headers[0];
 clear($('sheet-select'));for(const name of result.sheets)$('sheet-select').append(new Option(name,name));$('sheet-select').value=result.sheet;$('sheet-wrap').classList.toggle('hidden',result.sheets.length<=1);
 $('mapping').classList.remove('hidden');$('import-summary').classList.add('hidden');
 if(result.headers.includes('patient_id')&&result.headers.includes('timeline_text'))await confirmImport();
}
async function confirmImport(){
 invalidateImport();
 const ticket=requestCounter;
 const result=await api('/api/import/confirm',{dataset_id:datasetId,id_column:$('id-column').value,text_column:$('text-column').value});
 if(ticket!==requestCounter)return;
 importInfo=result;
 const summary=clear($('import-summary'));summary.append(node('strong','',t('✓ {0}例校验通过',fmt(importInfo.total))),node('span','',t(' · 合计{0}字符',fmt(importInfo.total_chars))));
 for(const warning of importInfo.warnings)summary.append(node('p','warning-text',warning));summary.classList.remove('hidden');
 if(!currentRun||!['running','pausing'].includes(currentRun.status)){currentRun=null;clearTimeout(pollTimer);$('progress-panel').classList.add('hidden');$('export-button').disabled=true;$('audit-button').disabled=true;$('pause-button').disabled=true;$('resume-button').classList.add('hidden');$('pause-button').classList.remove('hidden');renderRows(importInfo.rows.map((r,i)=>({...r,index:i,status:'pending',final:{},truncation:'pending'})));$('stat-total').textContent=fmt(importInfo.total);$('stat-positive').textContent='—';$('stat-negative').textContent='—';$('stat-review').textContent='—';$('case-count').textContent=fmt(importInfo.total);selectedDetail={case:importInfo.first_case,result:{}};selectedIndex=0;renderDetail();}
 updateReady();message('病例已导入，原始文本完整保留。');
}
async function startRun(){
 const button=$('run-button'), settings=config(), currentDataset=datasetId;
 button.disabled=true;
 try{
  currentRun=await api('/api/runs',{dataset_id:currentDataset,config:settings});
  selectedIndex=null;selectedDetail=null;renderRun();await selectCase(0);schedulePoll();
 }finally{updateReady();}
}
function schedulePoll(){clearTimeout(pollTimer);if(currentRun&&['running','pausing'].includes(currentRun.status))pollTimer=setTimeout(()=>guarded(pollRun),2000);}
async function pollRun(){if(!currentRun)return;const id=currentRun.id;const before=currentRun.rows?.find(r=>r.index===selectedIndex)?.status;const run=await api('/api/runs/'+id);if(currentRun?.id!==id)return;currentRun=run;renderRun();const after=run.rows.find(r=>r.index===selectedIndex)?.status;if(before!==after&&selectedIndex!==null)await selectCase(selectedIndex);schedulePoll();}
function renderRun(){
 const run=currentRun;if(!run)return;renderRows(run.rows);$('case-count').textContent=fmt(run.total);$('stat-total').textContent=fmt(run.total);
 $('stat-positive').textContent=fmt(run.rows.filter(r=>r.final.is_spc===true).length);$('stat-negative').textContent=fmt(run.rows.filter(r=>r.final.is_spc===false).length);$('stat-review').textContent=fmt(run.rows.filter(r=>r.status==='failure'||r.review_required).length);
 $('progress-panel').classList.remove('hidden');$('progress-title').textContent=`${t(stateNames[run.status]||run.status)} · ${t(run.method.name)}`;$('progress-count').textContent=[t('{0}例',run.completed+' / '+run.total),...[
  ['完整成功',run.success],['等级未评定',run.grade_unavailable],['人工已复核',run.human_reviewed],
  ['提取未完成',run.extraction_incomplete],['案例卡复核未完成',run.review_incomplete],
  ['引用未完成',run.evidence_incomplete],['结论冲突',run.classification_conflicts],['推理失败',run.failed]
 ].map(([label,n])=>t(label)+' '+(n||0))].join(' · ');$('progress-bar').max=run.total;$('progress-bar').value=run.completed;$('progress-stage').textContent=(run.current_index!==null?t('第{0}例 · ',run.current_index+1):'')+t(run.current_stage||'');
 $('pause-button').disabled=run.status!=='running';$('pause-button').classList.toggle('hidden',['paused','interrupted'].includes(run.status));$('resume-button').classList.toggle('hidden',!['paused','interrupted'].includes(run.status));$('export-button').disabled=false;$('audit-button').disabled=false;updateReady();
}
function renderRows(rows){
 const search=$('search').value.toLowerCase(),filter=$('filter').value;const body=clear($('case-rows'));let count=0;
 for(const row of rows){
  const final=row.final||{};
  if(search&&!`${row.patient_id} ${final.reason||''}`.toLowerCase().includes(search))continue;
  if(filter==='positive'&&final.is_spc!==true||filter==='negative'&&final.is_spc!==false||filter==='failure'&&!['failure','evidence_incomplete'].includes(row.status)||filter==='review'&&!row.review_required)continue;
  count++;const tr=node('tr',row.index===selectedIndex?'selected':'');tr.dataset.index=row.index;
  tr.append(node('td','',row.patient_id,true));
  const conclusion=node('td');const conflict=row.status==='classification_conflict';
  conclusion.append(node('span','badge '+(conflict?'review':row.status==='failure'?'failure':row.status==='pending'?'pending':final.is_spc?'spc':''),conflict?(typeof final.is_spc==='boolean'?(final.is_spc?'SPC':'非SPC')+'（模型结论）':'结论冲突'):row.status==='failure'?'运行失败':row.status==='pending'?'等待运行':final.is_spc?'SPC':'非SPC'));
  if(conflict&&typeof final.is_spc==='boolean')conclusion.append(node('span','badge review','结论冲突'));
  if(displayedType(final))conclusion.append(node('span','type-label',displayedType(final)));if(row.status==='review_incomplete')conclusion.append(node('span','badge review','复核未完成，保留初判'));if(row.status==='grade_unavailable')conclusion.append(node('span','badge review','等级未评定'));if(row.status==='extraction_incomplete')conclusion.append(node('span','badge review','提取未完成'));if(row.status==='evidence_incomplete')conclusion.append(node('span','badge review','引用未完成'));if(row.review_required)conclusion.append(node('span','badge review','待复核'));if(row.conclusion_source==='human')conclusion.append(node('span','badge reviewed','人工已复核'));if(row.conclusion_source==='model_reason')conclusion.append(node('span','badge review','按理由对齐'));tr.append(conclusion);
  const evidence=node('td');if(final.Evidence_level){const button=node('button','grade-button',final.Evidence_level);button.title=row.status==='evidence_incomplete'?'模型报告的等级；引用尚未核实':'查看诊断来源及独立性证据';button.addEventListener('click',event=>{event.stopPropagation();guarded(()=>selectCase(row.index,true));});evidence.append(button);}else evidence.textContent=row.grade_status==='unavailable'?'无法评定':'—';tr.append(evidence);
  tr.append(node('td','text-length',`${fmt(row.original_chars)} / ${fmt(row.submitted_chars)}`));
  const integrity=node('td','input-status '+(['unverified','not_submitted','partial_coverage'].includes(row.truncation)?'caution':''),integrityNames[row.truncation]||'等待运行');integrity.title=t('是否已核验完整输入。');tr.append(integrity);
  const reason=node('td','reason-cell',final.reason||t(row.error)||'—',true);reason.title=final.reason||row.error||'';tr.append(reason);
  tr.addEventListener('click',()=>guarded(()=>selectCase(row.index)));body.append(tr);
 }
 $('empty-state').classList.toggle('hidden',count>0);if(rows.length&&!count){$('empty-state').querySelector('strong').textContent=t('没有符合筛选条件的病例');}
}
async function selectCase(index,jump=false){
 if(!currentRun){if(importInfo){selectedIndex=index;selectedDetail=await api(`/api/datasets/${datasetId}/cases/${index}`);renderRows(importInfo.rows.map((r,i)=>({...r,index:i,status:'pending',final:{},truncation:'pending'})));renderDetail();}return;}
 const ticket=++detailCounter;const detail=await api(`/api/runs/${currentRun.id}/cases/${index}`);if(ticket!==detailCounter)return;
 selectedIndex=index;selectedDetail=detail;renderRows(currentRun.rows);renderDetail();showTab('source');
 if(jump){const found=$('detail-source').querySelector('mark:not(.independence)')||$('detail-source').querySelector('mark');if(found){found.classList.add('active-evidence');scrollEvidence(found);}else message(detail.result.evidence_note||'本例没有可定位的有效原文引用。');}
}
function showTab(name){for(const tab of document.querySelectorAll('.detail-tabs button'))tab.classList.toggle('selected',tab.dataset.tab===name);for(const id of ['source','assessment','integrity'])$('detail-'+id).classList.toggle('hidden',id!==name);}
function scrollEvidence(mark){const pane=$('detail-source');pane.scrollTop+=mark.getBoundingClientRect().top-pane.getBoundingClientRect().top-pane.clientHeight/2;}
function renderDetail(){
 if(!selectedDetail)return;const {case:caseInfo,result}=selectedDetail;$('detail-title').textContent=caseInfo.patient_id;$('detail-length').textContent=t('{0}字符',fmt(caseInfo.original_chars));
 const human=(result.human_review?.spans||[]).map(span=>({...span,human:true}));
 renderSource(caseInfo.timeline_text,[...(result.evidence||[]),...(result.extraction_preview?.evidence||[]),...(result.source_review_clues||[]),...human]);renderAssessment(caseInfo,result);renderIntegrity(caseInfo,result);
}
function renderSource(source,evidence,container=$('detail-source')){
 const target=clear(container),article=node('div','source-text');
 // Server offsets are Unicode code points; JS strings use UTF-16. Convert
 // once, so evidence after an emoji still points to the correct source text.
 const points=Array.from(source);const intervals=evidence.filter(e=>e.matched&&Number.isInteger(e.start)&&Number.isInteger(e.end)).map((e,i)=>({...e,key:i})).sort((a,b)=>a.start-b.start||b.end-a.end);
 const merged=[];
 if(intervals.some(span=>span.human||span.cue)){
  const boundaries=[...new Set(intervals.flatMap(span=>[span.start,span.end]))].sort((a,b)=>a-b);
  for(let i=0;i<boundaries.length-1;i++){
   const start=boundaries[i],end=boundaries[i+1],cover=intervals.filter(span=>span.start<=start&&span.end>=end);
   const span=cover.filter(item=>item.human).sort((a,b)=>b.key-a.key)[0]||
    cover.find(item=>!item.cue&&item.purpose==='independence')||cover.find(item=>!item.cue)||cover[0];
   if(!span)continue;
   const last=merged[merged.length-1];
   if(last?.key===span.key&&last.end===start)last.end=end;else merged.push({...span,start,end});
  }
 }else{
  for(const span of intervals){const last=merged[merged.length-1];if(last&&span.start<last.end){last.end=Math.max(last.end,span.end);if(span.purpose==='independence')last.purpose='independence';}else merged.push({...span});}
 }
 let cursor=0;for(const span of merged){if(span.start<cursor||span.end>points.length)continue;article.append(document.createTextNode(points.slice(cursor,span.start).join('')));const mark=node('mark',span.human?'human-mark '+span.purpose:span.cue?'candidate-mark':span.purpose==='independence'?'independence':'',points.slice(span.start,span.end).join(''),true);mark.dataset.start=span.start;mark.dataset.end=span.end;mark.title=span.human?'人工标注 · '+reviewPurposes[span.purpose]:span.cue?'原文引用':evidencePurpose(span.purpose);article.append(mark);cursor=span.end;}article.append(document.createTextNode(points.slice(cursor).join('')));target.append(article);
 if(!source)target.append(node('p','muted','没有原文。'));
}
function evidenceMark(marks,evidence){return marks.find(mark=>Number(mark.dataset.start)<=evidence.start&&Number(mark.dataset.end)>=evidence.end)||
 marks.find(mark=>Number(mark.dataset.start)<evidence.end&&evidence.start<Number(mark.dataset.end));}
function evidencePurpose(purpose){return {independence:'独立性证据',diagnosis:'诊断证据',assessment:'判定依据',extraction:'提取证据'}[purpose]||'原文证据';}
async function openHumanReview(){
 const library=await api('/api/case-library');
 const result=selectedDetail.result,review=result.human_review, final=review?.final;
 reviewContext={runId:currentRun.id,index:selectedIndex,source:selectedDetail.case.timeline_text,
  revision:review?.revision||0,spans:(review?.spans||[]).map(span=>({...span,human:true}))};
 $('review-form').reset();
 $('review-case-id').textContent=selectedDetail.case.patient_id;
 $('review-decision').value=final?(final.is_spc?'spc':'negative'):'';
 $('review-type').value=String(final?.SPC_type||3);
 $('review-grade').value=final?.Evidence_level||'';
 $('review-reason').value=final?.reason||'';
 const libraryCard=result.case_library_card||review?.experience_card;
 $('review-publish').checked=result.case_library_member??Boolean(review?.experience_card);
 const links=clear($('review-link'));links.append(new Option('新增经验',''));
 for(const e of library.entries.filter(e=>e.card.id!==review?.experience_card?.id))links.append(new Option(e.card.title||e.card.id,e.card.id));
 links.value=review?.linked_experience_id||'';
 $('review-keywords').value=libraryCard?.keywords.join('，')||'';
 $('review-lesson').value=libraryCard?.lesson||'';
 $('review-co').value=(libraryCard?.co_cues||[]).join('，');$('review-scope').value=libraryCard?.scope||'local';
 $('review-error').textContent='';
 updateReviewFields();renderReviewMarks();$('review-dialog').showModal();
}
function updateReviewFields(){
 $('review-type-row').classList.toggle('hidden',$('review-decision').value!=='spc');
 for(const id of ['review-keywords','review-lesson','review-co','review-scope'])$(id).disabled=!!$('review-link').value;
 $('review-card-fields').classList.toggle('hidden',!$('review-publish').checked);
}
function renderReviewMarks(){
 const pane=$('review-source'),position=pane.scrollTop;
 renderSource(reviewContext.source,reviewContext.spans,pane);pane.scrollTop=position;
 const list=clear($('review-marks'));
 reviewContext.spans.forEach((span,index)=>{
  const item=node('li',''),remove=node('button','text-button','移除');
  remove.type='button';remove.addEventListener('click',()=>{reviewContext.spans.splice(index,1);renderReviewMarks();});
  item.append(node('span','',reviewPurposes[span.purpose]+' · '+span.quote),remove);list.append(item);
 });
}
function markReviewSelection(){
 const article=$('review-source').querySelector('.source-text'),selection=window.getSelection();
 if(!selection?.rangeCount||selection.isCollapsed)throw Error('请先在复核窗口的原文中选中文字。');
 const range=selection.getRangeAt(0);
 if(!article.contains(range.startContainer)||!article.contains(range.endContainer))throw Error('请选择原文区域内的文字。');
 const prefix=document.createRange();prefix.selectNodeContents(article);prefix.setEnd(range.startContainer,range.startOffset);
 const quote=range.toString(),start=Array.from(prefix.toString()).length,end=start+Array.from(quote).length;
 if(!quote.trim())throw Error('标注中需要包含文字。');
 if(reviewContext.spans.length>=50)throw Error('最多保存50处原文标注。');
 const purpose=$('review-purpose').value;
 reviewContext.spans.push({start,end,quote,purpose,matched:true,human:true});
 selection.removeAllRanges();renderReviewMarks();
}
async function saveHumanReview(event){
 event.preventDefault();
 const context=reviewContext,button=$('save-review'),errorBox=$('review-error');
 errorBox.textContent='';button.disabled=true;
 const isSpc=$('review-decision').value==='spc';
 try{
  const reviewed=await api(`/api/runs/${context.runId}/cases/${context.index}/review`,{
   revision:context.revision,is_spc:isSpc,SPC_type:isSpc?Number($('review-type').value):0,
   Evidence_level:$('review-grade').value||null,reason:$('review-reason').value,marks:context.spans,
   publish:$('review-publish').checked,keywords:$('review-keywords').value.split(/[,，、\n]/).map(word=>word.trim()).filter(Boolean),
   co_cues:$('review-co').value.split(/[,，；;\n]+/).map(v=>v.trim()).filter(Boolean),scope:$('review-scope').value,linked_experience_id:$('review-link').value,lesson:$('review-lesson').value,
  });
  $('review-dialog').close();
  if(currentRun?.id===context.runId){
   currentRun=await api('/api/runs/'+context.runId);renderRun();
   if(selectedIndex===context.index){selectedDetail=reviewed;renderDetail();showTab('assessment');}
  }
  message((reviewed.result.human_review.experience_card||reviewed.result.human_review.linked_experience_id)?'已保存人工复核并加入案例库。':'已保存人工复核。');
 }catch(e){
  if($('review-dialog').open)errorBox.textContent=e.message;else error(e.message);
 }finally{button.disabled=false;}
}
function renderAssessment(caseInfo,result){
 const target=clear($('detail-assessment')),final=result.final||{};
 if(result.case_card_review){const audit=result.case_card_review;const names={no_match:'未命中，采用初判',not_applicable:'卡片不适用，采用初判',review_failed:'复核失败',review_incomplete:'复核未完成，保留初判','non-SPC':'非 SPC',SPC:'SPC'};target.append(node('p','result-note',`E1 初判 ${audit.initial.is_spc?'SPC':'非 SPC'} · ${audit.branch==='independent'?'独立复核':audit.branch==='explicit_with_cards'?'显式标准＋卡片':'案例卡'}：${names[audit.outcome]}`));}
 if(result.output_format_review?.required)target.append(node('p','result-note',t('输出格式待核查：{0}',t(result.output_format_review.note))));
 if(result.conclusion_source==='regex_rules')target.append(node('p','result-note','判定来源：纯Regex固定规则 · 未使用模型。命中规则：'+(result.rule_applied||'—')));
 if(currentRun&&result.status){
  const button=node('button','secondary review-open',result.human_review?'编辑人工复核':'开始人工复核');
  button.type='button';button.addEventListener('click',()=>guarded(openHumanReview));target.append(button);
 }
 if(result.status==='classification_conflict'){
  const raw=result.model_final||{};
  if(result.pair_assessment)target.append(node('pre','',JSON.stringify(result.pair_assessment,null,2)));
  target.append(node('div','notice error',result.error),node('p','','模型原始结构化结论：'+(typeof raw.is_spc==='boolean'?(raw.is_spc?'SPC':'非SPC'):'待复核')),
   node('p','','模型原始理由：'+(raw.reason||'—')),node('p','muted','模型报告等级（未核实）：'+(raw.Evidence_level||'—')));
 }
 if(result.status==='evidence_incomplete')target.append(node('div','notice error',t('模型已返回结论，但证据定位未完成：{0}',t(result.evidence_error||'没有有效引用。'))));
 if(result.timeline_loop_recoveries?.length)target.append(node('div','notice error','证据编号重复，重试后仅保留已生成的更新。请复核记录 '+result.timeline_loop_recoveries.map(r=>r.record_id+'（'+r.actions+' 条更新）').join('、')));
 else if(result.status==='extraction_incomplete')target.append(node('div','notice error','提取重复中止 · SPC 判定仅基于已生成的去重事件，请复核。'));
 if(result.extraction_preview)target.append(node('p','result-note',result.extraction_preview.note),node('p','muted',`只读提取预览：${result.extraction_preview.deduplication.original_count}条→${result.extraction_preview.deduplication.unique_count}条；没有重新调用模型。`));
 if(result.extraction_deduplication?.duplicates_removed)target.append(node('p','result-note',`完全相同事件已去重：${result.extraction_deduplication.original_count}条→${result.extraction_deduplication.unique_count}条；重复次数和原始输出均保留。`));
 if(result.grade_note)target.append(node('p','result-note',result.grade_note));
 if(result.technical_recovery?.extraction?.attempts?.length>1||result.technical_recovery?.reasoning?.attempts?.length>1||result.technical_recovery?.single_call?.attempts?.length>1)target.append(node('p','result-note','已进行有次数上限的技术重试，各次请求与响应均保留；不是Python自动改判。'));
 if(result.technical_recovery?.single_call?.attempts?.some(a=>a.loop_guard))target.append(node('p','result-note','Single call运行时重复检测已触发：同一事件或事件序列重复两轮即停止；最多重试一次。请核查原始输出。'));
 if(result.status==='failure')target.append(node('div','notice error',result.error||'本例处理失败，没有SPC结论。'));
 if(final.is_spc!==undefined){const section=node('section','assessment-section');const grade=!final.Evidence_level?(result.grade_status==='unavailable'?'证据等级无法评定':'证据等级待核定'):result.conclusion_source==='python_override'?`规则校正等级 ${final.Evidence_level}（待复核）`:result.status==='evidence_incomplete'?`模型报告等级 ${final.Evidence_level}（未核实）`:t('证据来源 {0}',final.Evidence_level);section.append(node('h4','',[final.is_spc?'SPC':'非SPC',result.status==='classification_conflict'?'结论冲突（模型结论，待复核）':'',displayedType(final),grade].filter(Boolean).map(label=>t(label)).join(' · ')),node('p','',final.reason,true));if(result.review_required)section.append(node('div','result-note',t('待复核：{0}',result.uncertainty_summary||t('模型提示存在不确定性。'))));target.append(section);}
 if(result.conclusion_source==='model_reason')target.append(node('p','result-note',
  `分类已按模型的明确文字结论对齐。模型原始 SPC_type 为 ${result.model_final.SPC_type}。`));
 if(result.id_recovery_audit?.length){
  const details=node('details','result-note');details.append(node('summary','','肿瘤编号恢复记录 · 原始临床判断未改写'),node('pre','',JSON.stringify(result.id_recovery_audit,null,2)));target.append(details);
 }
 if(result.unresolved_id_relations?.length)target.append(node('p','result-note',`有 ${result.unresolved_id_relations.length} 条辅助关系因编号歧义另行保留，未据此确定病灶归属，请人工复核。`));
 if(result.reason_validation_status==='missing')target.append(node('p','result-note','模型未提供理由；原始分类已保留，这不代表判断正确或不存在其他肿瘤。'));
 if(result.final_field_reconciliation?.original)target.append(node('p','result-note',
  'Python 自动改判 · 模型原判 '+(result.final_field_reconciliation.original.is_spc?'SPC':'非 SPC')+' · 待人工核查规则依据'));
 if(result.human_review){
  const review=result.human_review,raw=result.model_final||{};
  target.append(node('p','result-note',`人工已复核 · ${(result.case_library_member??Boolean(review.experience_card))?'已入案例库':'仅保存复核 / 当前未入库'} · ${review.spans.length}处原文标注`));
  const original=node('details','assessment-section');
  original.append(node('summary','',result.execution_kind==='regex'?'原始规则输出':'原始模型输出'),node('p','',raw.is_spc===undefined?'无有效模型结论':`${raw.is_spc?'SPC':'非SPC'} · 等级 ${raw.Evidence_level||'—'}`),
   node('p','',raw.reason||t(result.model_error)||'—',true));target.append(original);
 }
 if(result.program_flags?.length){const section=node('section','assessment-section');section.append(node('h4','','流程复核标记'));for(const label of new Set(result.program_flags.map(flag=>reviewNames[flag]||'其他流程检查项待复核，详见完整记录')))section.append(node('p','muted',label));target.append(section);}
 if(result.iterative_trace){const trace=result.iterative_trace;target.append(node('p','result-note',`Iterative：判断 ${trace.reasoning_rounds} 轮 · 反馈复核 ${trace.revision_rounds} 轮 · ${stopNames[trace.stop_reason]||'停止原因详见完整记录'}`));}
 if(result.evidence_note)target.append(node('div','result-note',(result.human_review?'模型定位记录：':'')+result.evidence_note));
 if(caseInfo.import_warnings?.length)target.append(node('p','muted',caseInfo.import_warnings.join('；')));
 if(result.events?.length){
  const section=node('section','assessment-section');
  section.append(node('h4','','按时间记录的肿瘤事件'));
  const summaryIds=new Map((result.tumors||[]).map(tumor=>[tumor.tumor_id,tumor.tumor_display_id||tumor.tumor_id]));
  for(const event of result.events){
   const card=node('div','event-card');
   const tumorId=event.tumor_display_id||summaryIds.get(event.tumor_id);
   const heading=[event.record_id&&`病历 ${event.record_id}`,tumorId&&`肿瘤 ${tumorId}`,event.site,event.histology].filter(Boolean).join(' · ');
   card.append(node('strong','',heading),node('small','',`${diagnosisNames[event.current_status]||event.current_status} / ${tumorNames[event.tumor_type]||event.tumor_type} · ${event.diagnosis_date_text||'诊断日期未明'}`),node('p','',event.change_summary));
   section.append(card);
  }
  target.append(section);
 }
 const displayTumors=result.tumors?.length?result.tumors:result.extraction_preview?.tumors;if(displayTumors?.length){const section=node('section','assessment-section');section.append(node('h4','','肿瘤汇总 / 提取事件'));for(const tumor of displayTumors){const card=node('div','event-card');card.append(node('strong','',`${tumor.tumor_display_id||tumor.tumor_id||''} ${tumor.site} · ${tumor.histology}`),node('small','',`${tumor.diagnosis_date_text||tumor.date||'日期未明'}${tumor.current_status?' · '+(diagnosisNames[tumor.current_status]||tumor.current_status):''}${tumor.tumor_type?' / '+(tumorNames[tumor.tumor_type]||tumor.tumor_type):''}`));section.append(card);}target.append(section);}
 if(result.relations?.length){const section=node('section','assessment-section');section.append(node('h4','','肿瘤关系'));for(const relation of result.relations){const card=node('div','event-card');card.append(node('strong','',`${relation.tumor_a} → ${relation.tumor_b} · ${relation.relation}`),node('p','',relation.reason));section.append(card);}target.append(section);}
 for(const [title,spans,isClue] of [['脚本返回的证据 · 点击返回原文',result.evidence?.length?result.evidence:result.extraction_preview?.evidence,false],['原文引用',result.source_review_clues,true]]){
  if(!spans?.length)continue;
  const section=node('section','evidence-list'+(isClue?' rule-clues':''));section.append(node('h4','',title));
  for(const evidence of spans){
   const button=node('button','evidence-item '+(isClue?'rule-clue':evidence.purpose==='independence'?'independence':''));
   const label=t({history:'既往癌史线索',boundary_lesion:'原位癌／上皮内瘤变线索',tumor_diagnosis:'肿瘤诊断线索',tumor_mention:'肿瘤相关线索'}[evidence.cue]||evidencePurpose(evidence.purpose));
   const context=(evidence.cue_context||[]).map(value=>({family:'含家族／亲属史',history:'含既往史',uncertain:'含疑似／待排表述',negated:'含否认／排除表述',metastasis:'含转移表述',recurrence:'含复发表述',postoperative:'含术后病史'})[value]).filter(Boolean).map(value=>t(value));
   button.append(node('small','',label+(context.length?' · '+context.join(' · '):'')+(evidence.record_id?' · '+evidence.record_id:'')+(evidence.match_method==='quote_whitespace_normalized'?' · '+t('引号/空白归一化定位'):evidence.matched?'':' · '+t('无法逐字匹配'))),document.createTextNode(evidence.quote));
   button.addEventListener('click',()=>{if(!evidence.matched){message('该引用未在原文中逐字匹配，未高亮。');return;}showTab('source');const marks=[...$('detail-source').querySelectorAll('mark')];const mark=evidenceMark(marks,evidence);if(mark){marks.forEach(m=>m.classList.remove('active-evidence'));mark.classList.add('active-evidence');scrollEvidence(mark);}});
   section.append(button);
  }
  target.append(section);
 }
 if(!result.status)target.append(node('p','muted','尚未运行，运行后显示模型结论与证据。'));
}
function addPair(dl,label,value){dl.append(node('dt','',label),node('dd','',value));}
function durationSeconds(value){return typeof value==='number'&&Number.isFinite(value)&&value>=0?value:null;}
function stageInferenceSeconds(stage){
 const elapsed=durationSeconds(stage.request_elapsed_seconds);if(elapsed!==null)return elapsed;
 const start=durationSeconds(stage.started_at),end=durationSeconds(stage.finished_at);
 if(start!==null&&end!==null&&end>=start)return end-start;
 const server=durationSeconds(stage.total_duration);return server===null?null:server/1e9;
}
function formatDuration(value){
 const seconds=durationSeconds(value);if(seconds===null)return '—';
 const hundredths=Math.round(seconds*100),hours=Math.floor(hundredths/360000),minutes=Math.floor(hundredths/6000)%60,remainder=(hundredths%6000/100).toFixed(2);
 return (hours?`${hours}小时 `:'')+(hours||minutes?`${minutes}分 `:'')+`${remainder}秒`;
}
function cumulativeInferenceTime(stages){
 const sent=(stages||[]).filter(stage=>stage.input_submitted===true);
 const recorded=sent.map(stageInferenceSeconds).filter(value=>value!==null);
 if(!recorded.length)return '—';
 const value=formatDuration(recorded.reduce((sum,seconds)=>sum+seconds,0));
 return recorded.length===sent.length?value:`已记录${value}（${recorded.length}/${sent.length}次调用）`;
}
function renderIntegrity(caseInfo,result){
 const target=clear($('detail-integrity')),dl=node('dl','integrity-grid');addPair(dl,'原始病历字符数',fmt(caseInfo.original_chars));addPair(dl,'已发送病历字符数',fmt(result.submitted_chars));if(result.conclusion_source==='regex_rules')addPair(dl,'本地规则已处理字符数',fmt(result.processed_chars));addPair(dl,'输入完整性',integrityNames[result.truncation]||'尚未运行');addPair(dl,'本例总耗时',formatDuration(result.elapsed));addPair(dl,'累计推理耗时（含重试）',result.conclusion_source==='regex_rules'?'不适用 · 0次模型调用':cumulativeInferenceTime(result.stages));target.append(dl);
 target.append(node('p','muted','推理耗时按每次模型调用开始至返回或报错计算，包含模型加载、输入处理和输出生成；重试计入累计耗时。旧记录优先使用已保存的起止时间，缺少时使用模型返回耗时；未记录的时间显示“—”。'));
 if(result.stages?.some(s=>s.source_view==='canonical_evidence_catalog'))target.append(node('p','result-note','Timeline按原脚本发送证据目录：同记录重复引用合并，纯空白不进入目录。已发送字符数按目录中可定位的原文片段去重计算；原始病历完整保存。'));
 target.append(node('p','muted','字符数按Unicode字符统计，包含空格与换行。H流程第二阶段只读取提取结果；该设计不等于原文截断。'));
 for(const stage of result.stages||[]){const box=node('section','stage-box');box.append(node('h4','',stage.stage));const details=node('dl','integrity-grid');if(stage.execution_kind==='regex'){addPair(details,'规则处理耗时',formatDuration(stage.rule_elapsed_seconds));addPair(details,'本阶段处理字符数',fmt(stage.source_chars));addPair(details,'模型调用次数','0');addPair(details,'是否截断','否 · 本地完整处理');box.append(details);target.append(box);continue;}addPair(details,'模型',stage.model);addPair(details,stage.execution_kind==='regex'?'规则处理耗时':'本阶段推理耗时',stage.execution_kind==='regex'?formatDuration(stage.rule_elapsed_seconds):stage.input_submitted===false?'未发送':formatDuration(stageInferenceSeconds(stage)));addPair(details,'本阶段原文字符数',fmt(stage.source_chars));addPair(details,'提示词字符数',fmt(stage.prompt_chars));addPair(details,'输入token（服务端）',fmt(stage.prompt_eval_count));addPair(details,stage.token_measurement==='exact_calibrated_bpe'?'容量计数（精确BPE）':stage.token_measurement==='native_template_estimate'?'容量估算（含模板预留）':'容量计数（保守上界）',fmt(stage.capacity_tokens));if(stage.automatic_bos_tokens)addPair(details,'后端自动起始token',fmt(stage.automatic_bos_tokens));addPair(details,'上下文 / 输出预留',`${fmt(stage.context_limit)} / ${fmt(stage.reserved_output_tokens)}`);addPair(details,'是否发送',stage.input_submitted?'是':'否');if(stage.output_parsing?.identical_duplicates_removed)addPair(details,'相同JSON重复输出',`${stage.output_parsing.json_object_count}份已合并，原始响应保留`);if(stage.output_parsing?.presentation_text_preserved)addPair(details,'JSON外说明文字','已保留完整原始响应 · 待核查');if(stage.output_parsing?.evidence_json_repair)addPair(details,'引文JSON封装','已修复引号转义/闭合，临床文字保留');if(stage.extraction_loop_guard)addPair(details,'提取循环保护',`连续${stage.extraction_loop_guard.consecutive_identical}条相同事件，已停止；本次输出未完成`);if(stage.experience_card_ids?.length)addPair(details,'参考案例条目',stage.experience_card_ids.join('、'));for(const hit of stage.experience_triggers||[]){const base=stage.experience_offset_base||0;addPair(details,hit.id,hit.spans.map(s=>s.quote+'（第'+(base+s.start+1)+'字）').join(' ＋ '));}if(stage.tokenizer_profile)addPair(details,'已核对分词器',stage.tokenizer_profile);addPair(details,'输入精确核验',stage.input_verified?'通过':'未精确核验');addPair(details,'输出是否达到长度上限',stage.output_truncated?'是':'否');box.append(details);if(stage.input_integrity_note)box.append(node('p','muted',stage.input_integrity_note));if(stage.renderer)box.append(node('p','muted',`本机原生模板：${stage.renderer}；思考模式沿用模型默认设置。`));if(stage.blocked)box.append(node('p','muted','容量不足，已阻止本阶段发送。'));target.append(box);}
}
async function openRun(runId,index=0){
 clearTimeout(pollTimer);currentRun=await api('/api/runs/'+runId);selectedIndex=null;
 renderRun();await selectCase(index);schedulePoll();
}
function resetDeletedRunView(){
 clearTimeout(pollTimer);detailCounter++;currentRun=null;selectedDetail=null;selectedIndex=null;
 $('progress-panel').classList.add('hidden');$('export-button').disabled=true;$('audit-button').disabled=true;
 $('pause-button').disabled=true;$('resume-button').classList.add('hidden');
 const rows=(importInfo?.rows||[]).map((row,index)=>({...row,index,status:'pending',final:{},truncation:'pending'}));renderRows(rows);
 $('case-count').textContent=fmt(rows.length);$('stat-total').textContent=fmt(rows.length);
 for(const id of ['stat-positive','stat-negative','stat-review'])$(id).textContent='—';
 $('detail-title').textContent=t('临床原文与证据');$('detail-length').textContent=t('等待选择');
 for(const id of ['detail-source','detail-assessment','detail-integrity'])clear($(id));
 $('detail-source').append(node('p','muted','请从历史批次中选择，或导入病例开始分析。'));updateReady();
}
async function historyGuarded(action){
 $('history-error').textContent='';try{await action();}catch(error){$('history-error').textContent=error.message;}
}
async function deleteHistoryRun(run){
 if(!confirm(`删除批次“${run.file_name}”（${run.total}例）？\n该批次会移入“已删除批次”，可恢复。已入库的案例会保留。`))return;
 await api(`/api/runs/${run.id}/delete`,{confirm_id:run.id});
 if(currentRun?.id===run.id)resetDeletedRunView();
 await showHistory(false);message('批次已移入已删除区，可以恢复。');
}
async function trashHistoryRun(run){
 if(!confirm(`将批次“${run.file_name}”（${run.total}例；编号${run.id}）移到系统废纸篓？\n该批次的输入、结果、原始响应和人工复核将一起移出工作台，无法在工作台中恢复；已入库的案例保留。\n本操作不会清空系统废纸篓。`))return;
 await api(`/api/runs/${run.id}/trash`,{confirm_id:run.id});
 await showHistory(true);message('批次已移到系统废纸篓；已入库案例保留。');
}
async function revealDeletedRun(run){
 if(!run.folder_path)throw Error('请先点击“刷新列表”，获取该批次的文件夹路径。');
 $('history-location').classList.remove('hidden');
 $('history-location-title').textContent=`${run.file_name} · 批次 ${run.id}`;
 $('history-folder-path').value=run.folder_path;
 $('history-location-status').textContent=t('正在请求打开访达；完整路径已显示，可以直接复制。');
 try{
  await api(`/api/runs/${run.id}/reveal`,{});
  $('history-location-status').textContent=t('已发送打开请求。如没有窗口，请复制下方路径，在访达按 Command+Shift+G，粘贴后回车。');
 }catch(error){
  $('history-location-status').textContent=`${error.message} 也可复制下方完整路径，手动前往。`;
 }
}
async function copyHistoryFolderPath(){
 const field=$('history-folder-path');if(!field.value)return;
 try{
  await navigator.clipboard.writeText(field.value);
  $('history-location-status').textContent=t('路径已复制。请切换到访达，按 Command+Shift+G，粘贴路径后回车。');
 }catch(error){
  field.focus();field.select();
  $('history-location-status').textContent=t('请按 Command+C 复制已选中的路径，再到访达按 Command+Shift+G 前往。');
 }
}
async function showHistory(deleted=false){
 historyDeleted=deleted;
 $('history-location').classList.add('hidden');$('history-folder-path').value='';
 const runs=sortRuns(await api(deleted?'/api/deleted-runs':'/api/runs')),list=clear($('history-list'));
 $('toggle-deleted-history').textContent=t(deleted?'返回历史批次':'查看已删除批次');
 if(!runs.length)list.append(node('p','muted',deleted?'没有已删除的批次。':'还没有批量运行记录。'));
 for(const run of runs){
  const item=node('div','history-item'),copy=node('div'),actions=node('div','history-actions');
  copy.append(node('strong','',run.file_name,true),node('p','',`${t(run.method.name)} · ${t('{0}例',run.total)} · ${new Date(deleted?run.deleted_at:run.created_at).toLocaleString(uiLanguage==='en'?'en':'zh-CN')} · ${t(deleted?'已删除':stateNames[run.status]||run.status)}`));
  if(deleted){
   const restore=node('button','secondary','恢复批次');restore.addEventListener('click',()=>historyGuarded(async()=>{await api(`/api/runs/${run.id}/restore`,{});await showHistory(true);message('批次已恢复到历史列表。');}));
   const trash=node('button','quiet danger','移到废纸篓');trash.title=t('将该批次移出工作台，送入系统废纸篓');trash.addEventListener('click',()=>historyGuarded(()=>trashHistoryRun(run)));
   const reveal=node('button','secondary','显示文件夹位置');reveal.title=t('显示完整路径，同时尝试在访达中选中该批次');reveal.addEventListener('click',()=>historyGuarded(()=>revealDeletedRun(run)));actions.append(restore,trash,reveal);
  }else{
   const open=node('button','secondary','打开批次 →');open.addEventListener('click',()=>guarded(async()=>{$('history-dialog').close();await openRun(run.id);}));
   const remove=node('button','quiet danger','删除');remove.disabled=['running','pausing'].includes(run.status);remove.title=remove.disabled?'请先暂停，待当前病例结束后删除':'移入已删除批次，可恢复';remove.addEventListener('click',()=>historyGuarded(()=>deleteHistoryRun(run)));actions.append(open,remove);
  }
  item.append(copy,actions);list.append(item);
 }
 if(!$('history-dialog').open)$('history-dialog').showModal();
}
function sortRuns(runs){
 return [...runs].sort((a,b)=>(Date.parse(b.created_at)||0)-(Date.parse(a.created_at)||0)||String(b.id).localeCompare(String(a.id)));
}
function renderLibraryList(){
 const list=clear($('case-library-list')),query=$('case-library-search').value.trim().toLowerCase();
 const entries=(caseLibrary?.entries||[]).filter(entry=>JSON.stringify(entry.card).toLowerCase().includes(query));
 $('case-library-count').textContent='· '+t('{0}条',caseLibrary?.entries.length||0);
 if(!entries.length)list.append(node('p','muted',query?'没有符合条件的案例。':'案例库为空，可点击新增案例。'));
 for(const entry of entries){
  const card=entry.card, translated=uiLanguage==='en'?cardTranslations.get(cardTranslationKey(card)):null;
  const button=node('button','library-card '+(editingCaseId===card.id?'selected':''));button.type='button';
  button.append(node('strong','',translated?.title||(uiLanguage==='zh'?card.title:'')||card.id,true),node('small','',`${t(({builtin:'内置案例',review:'人工复核入库',user:'本机新增',import:'文件导入'})[entry.origin]||'案例')}${card.source_case?' · '+card.source_case:''}`),node('span','',(translated?.lesson||(uiLanguage==='zh'?(card.lesson||card.case_summary):'')||'').slice(0,140),true));
  button.addEventListener('click',()=>selectLibraryCase(card.id));list.append(button);
 }
}
function selectLibraryCase(id){
 $('case-library-form').dataset.edited='false';
 editingCaseId=id||null;const entry=caseLibrary?.entries.find(item=>item.card.id===id),card=entry?.card||{};
 $('case-library-editor-title').textContent=t(entry?'查看 / 编辑案例':'新增案例');
 $('memory-title').value=card.title||'';$('memory-cues').value=(card.co_cues||[]).join('，');$('memory-scope').value=card.scope||'local';
 const sources=clear($('memory-sources'));for(const s of entry?.review_sources||[]){const b=node('button','text-button',s.patient_id+' · '+t('查看复核来源'));b.type='button';b.onclick=()=>guarded(async()=>{$('case-library-dialog').close();await openRun(s.run_id,s.index);});sources.append(b);if(s.annotation){const a=node('details'),label=node('summary','','医生标注理由');a.append(label,node('p','',s.annotation));sources.append(a);}}
 $('library-case-id').value=card.id||t('保存后自动生成');$('library-source-case').value=card.source_case||'';
 $('library-keywords').value=card.keywords?.join('，')||'';$('library-summary').value=card.case_summary||'';$('library-lesson').value=card.lesson||'';
 $('delete-library-case').disabled=!entry;$('view-library-source').disabled=!entry?.source_location;
 $('case-library-error').textContent='';renderLibraryList();showCardTranslation(card);
}
const cardTranslations=new Map();
let cardTranslationRequest=0;
function cardTranslationKey(card){return JSON.stringify(card);}
async function showCardTranslation(card, generate=false){
 const request=++cardTranslationRequest;
 const fields=['memory-title','memory-cues','library-keywords','library-summary','library-lesson'];
 const status=$('card-translation'), trigger=$('translate-card');
 trigger.classList.add('hidden');
 trigger.onclick=()=>showCardTranslation(card,true);
 const translatedView=uiLanguage==='en'&&!!card.id;
 for(const id of fields)$(id).readOnly=translatedView;
 $('save-library-case').disabled=translatedView||librarySaving;
 status.textContent='';
 if(!translatedView)return;
 const key=cardTranslationKey(card);
 try{
  let copy=cardTranslations.get(key);
  if(!copy){
   const model=$('model-select').value;
   if(generate)status.textContent=t('正在用本机模型翻译案例…');
   copy=await api('/api/case-library/translate',{id:card.id,generate,model,ollama_url:$('ollama-url').value});
   if(!copy){if(request===cardTranslationRequest)trigger.classList.remove('hidden');return;}
   cardTranslations.set(key,copy);
  }
  if(request!==cardTranslationRequest)return;
  $('memory-title').value=copy.title||'';
  $('memory-cues').value=(copy.co_cues||[]).join(', ');
  $('library-keywords').value=(copy.keywords||[]).join(', ');
  $('library-summary').value=copy.case_summary||'';
  $('library-lesson').value=copy.lesson||'';
  status.textContent=t('本机模型译文 · 切换中文可编辑原卡。');
  renderLibraryList();
 }catch(error){
  if(request===cardTranslationRequest){status.textContent=t('案例译文未完成，正在显示原文。');trigger.classList.remove('hidden');}
 }
}
async function loadCaseLibrary(preferId){
 caseLibrary=await api('/api/case-library');
 const id=caseLibrary.entries.some(entry=>entry.card.id===(preferId||editingCaseId))?(preferId||editingCaseId):caseLibrary.entries[0]?.card.id;
 selectLibraryCase(id);
}
async function showCaseLibrary(){
 await loadCaseLibrary();if(!$('case-library-dialog').open)$('case-library-dialog').showModal();
}
function libraryBusy(busy){
 librarySaving=busy;
 for(const id of ['save-library-case','delete-library-case','new-library-case','refresh-case-library','library-source-case','library-keywords','library-summary','library-lesson'])$(id).disabled=busy;
 if(!busy){$('delete-library-case').disabled=!editingCaseId;$('save-library-case').disabled=uiLanguage==='en'&&!!editingCaseId;}
 updateReady();
}
async function saveLibraryCase(event){
 event.preventDefault();if(librarySaving||!caseLibrary||(uiLanguage==='en'&&editingCaseId))return;
 const id=editingCaseId,card={keywords:$('library-keywords').value.split(/[，,;；\n]+/).map(value=>value.trim()).filter(Boolean),lesson:$('library-lesson').value.trim()};
 if($('memory-title').value.trim())card.title=$('memory-title').value.trim();
 const cues=$('memory-cues').value.split(/[,，；;\n]+/).map(x=>x.trim()).filter(Boolean);
 if(cues.length){card.co_cues=cues;card.scope=$('memory-scope').value;}
 if(id)card.id=id;
 if($('library-source-case').value.trim())card.source_case=$('library-source-case').value.trim();
 if($('library-summary').value.trim())card.case_summary=$('library-summary').value.trim();
 libraryBusy(true);$('case-library-error').textContent='';
 try{caseLibrary=await api(id?`/api/case-library/${encodeURIComponent(id)}/save`:'/api/case-library/save',{revision:caseLibrary.revision,card});selectLibraryCase(caseLibrary.saved_id||id);message('案例已保存，将用于新批次。');}
 catch(error){$('case-library-error').textContent=error.message;}
 finally{libraryBusy(false);}
}
async function deleteLibraryCase(){
 if(!editingCaseId||librarySaving||!confirm('从案例库删除当前案例？新批次将不再检索它，历史批次保存的内容会保留。'))return;
 libraryBusy(true);$('case-library-error').textContent='';
 try{caseLibrary=await api(`/api/case-library/${encodeURIComponent(editingCaseId)}/delete`,{revision:caseLibrary.revision});selectLibraryCase(caseLibrary.entries[0]?.card.id);message('案例已从案例库移除。');}
 catch(error){$('case-library-error').textContent=error.message;}
 finally{libraryBusy(false);}
}
async function downloadCsv(){
 const field=$('csv-filename'), name=field.value.trim();
 if(!name||/[\x00-\x1f\x7f/\\]/.test(name)){
  $('csv-error').textContent=t('请输入有效文件名。');return;
 }
 const id=$('csv-form').dataset.runId;
 const filename=/\.csv$/i.test(name)?name:name+'.csv';
 location.href=`/api/runs/${encodeURIComponent(id)}/export.csv?filename=${encodeURIComponent(filename)}`;
 $('csv-dialog').close();
}
async function switchLanguage(){
 if(librarySaving)return;
 if($('case-library-dialog').open&&uiLanguage==='zh'&&$('case-library-form').dataset.edited==='true'&&!confirm(t('切换语言会放弃未保存的案例修改。继续？')))return;
 uiLanguage=uiLanguage==='en'?'zh':'en';
 try{localStorage.setItem('spc-language',uiLanguage);}catch{}
 applyLanguage();
 if(currentRun)renderRun();
 else if(importInfo)renderRows(importInfo.rows.map((row,index)=>({...row,index,status:'pending',final:{},truncation:'pending'})));
 renderDetail();
 updateReady();
 if($('history-dialog').open)await showHistory(historyDeleted);
 if($('case-library-dialog').open)selectLibraryCase(editingCaseId);
 if(environment&&!$('case-library-dialog').open)await refreshEnvironment();
}
function setupEvents(){
 for(const id of ['language-switch','library-language-switch'])$(id).addEventListener('click',()=>guarded(switchLanguage));
 const showGuide=()=>{$('hide-guide').checked=localStorage.getItem('spc-hide-guide')==='1';$('guide').showModal();};
 for(const id of ['help-button','nav-help'])$(id).addEventListener('click',showGuide);
 $('enter-app').addEventListener('click',()=>{localStorage.setItem('spc-hide-guide',$('hide-guide').checked?'1':'0');$('guide').close();});$('close-guide').addEventListener('click',()=>$('guide').close());
 $('reset-run-parameters').addEventListener('click',()=>{
  for(const id of ['temperature','seed','num-ctx','num-predict','timeout']){const input=$(id);input.value=input.defaultValue;}
  showContextDefault();
 });
 $('model-select').addEventListener('change',()=>{showContextDefault();updateReady();});$('refresh-models').addEventListener('click',()=>guarded(refreshEnvironment));
 $('manage-case-library').addEventListener('click',()=>guarded(showCaseLibrary));
 $('close-case-library').addEventListener('click',()=>$('case-library-dialog').close());
 $('new-library-case').addEventListener('click',()=>selectLibraryCase(null));
 $('refresh-case-library').addEventListener('click',async()=>{try{await loadCaseLibrary();}catch(error){$('case-library-error').textContent=error.message;}});
 $('case-library-search').addEventListener('input',renderLibraryList);
 $('case-library-form').addEventListener('input',()=>{$('case-library-form').dataset.edited='true';});
 $('case-library-form').addEventListener('submit',saveLibraryCase);
 $('delete-library-case').addEventListener('click',deleteLibraryCase);
 $('view-library-source').addEventListener('click',()=>guarded(async()=>{const source=caseLibrary?.entries.find(entry=>entry.card.id===editingCaseId)?.source_location;if(source){$('case-library-dialog').close();await openRun(source.run_id,source.index);}}));
 $('close-review').addEventListener('click',()=>$('review-dialog').close());
 $('review-decision').addEventListener('change',updateReviewFields);
 $('review-link').addEventListener('change',updateReviewFields);
 $('review-publish').addEventListener('change',updateReviewFields);
 $('review-mark').addEventListener('pointerdown',event=>event.preventDefault());
 $('review-mark').addEventListener('click',()=>{try{$('review-error').textContent='';markReviewSelection();}catch(e){$('review-error').textContent=e.message;}});
 $('review-form').addEventListener('submit',saveHumanReview);
 $('ollama-url').addEventListener('input',invalidateConnection);
 $('file-input').addEventListener('change',event=>{if(event.target.files[0])guarded(()=>importPreview(event.target.files[0]));});
 $('dropzone').addEventListener('keydown',event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();$('file-input').click();}});
 for(const kind of ['dragenter','dragover'])$('dropzone').addEventListener(kind,event=>{event.preventDefault();$('dropzone').classList.add('dragover');});for(const kind of ['dragleave','drop'])$('dropzone').addEventListener(kind,event=>{event.preventDefault();$('dropzone').classList.remove('dragover');});$('dropzone').addEventListener('drop',event=>{if(event.dataTransfer.files[0])guarded(()=>importPreview(event.dataTransfer.files[0]));});
 $('confirm-import').addEventListener('click',()=>guarded(confirmImport));$('sheet-select').addEventListener('change',()=>guarded(()=>importPreview(importFile,$('sheet-select').value)));
 for(const id of ['id-column','text-column'])$(id).addEventListener('change',invalidateImport);
 $('demo-button').addEventListener('click',()=>guarded(async()=>{clearTimeout(pollTimer);currentRun=await api('/api/demo',{});selectedIndex=null;renderRun();await selectCase(0);message('已载入虚构演示。结果为预设值，没有调用模型。');}));
 $('run-button').addEventListener('click',()=>guarded(startRun));$('pause-button').addEventListener('click',()=>guarded(async()=>{currentRun=await api(`/api/runs/${currentRun.id}/pause`,{});renderRun();schedulePoll();}));$('resume-button').addEventListener('click',()=>guarded(async()=>{currentRun=await api(`/api/runs/${currentRun.id}/resume`,{});renderRun();schedulePoll();}));
 $('export-button').addEventListener('click',()=>{
  if(!currentRun)return;
  $('csv-form').dataset.runId=currentRun.id;
  $('csv-filename').value='spc_results.csv';
  $('csv-error').textContent='';
  $('csv-dialog').showModal();
  $('csv-filename').select();
 });
 $('csv-cancel').addEventListener('click',()=>$('csv-dialog').close());
 $('csv-form').addEventListener('submit',event=>{event.preventDefault();guarded(downloadCsv);});$('audit-button').addEventListener('click',()=>{if(currentRun)location.href=`/api/runs/${currentRun.id}/audit.json`;});
 for(const id of ['search','filter'])$(id).addEventListener('input',()=>{if(currentRun)renderRows(currentRun.rows);else if(importInfo)renderRows(importInfo.rows.map((r,i)=>({...r,index:i,status:'pending',final:{},truncation:'pending'})));});
 for(const tab of document.querySelectorAll('.detail-tabs button'))tab.addEventListener('click',()=>showTab(tab.dataset.tab));
 $('nav-history').addEventListener('click',()=>guarded(showHistory));$('nav-work').addEventListener('click',()=>window.scrollTo({top:0,behavior:'smooth'}));$('close-history').addEventListener('click',()=>$('history-dialog').close());
 $('toggle-deleted-history').addEventListener('click',()=>historyGuarded(()=>showHistory(!historyDeleted)));
 $('refresh-history').addEventListener('click',()=>historyGuarded(()=>showHistory(historyDeleted)));
 $('copy-history-path').addEventListener('click',copyHistoryFolderPath);
 if(localStorage.getItem('spc-hide-guide')!=='1')showGuide();
}
async function init(){
 applyLanguage();boot=await api('/api/bootstrap');setupEvents();updateReady();
 $('app-version').textContent='v'+boot.version;
 try{const saved=localStorage.getItem('spc-ollama-url');if(saved)$('ollama-url').value=saved;}catch{}
 await refreshEnvironment();const runs=sortRuns(await api('/api/runs'));if(runs.length){currentRun=await api('/api/runs/'+runs[0].id);renderRun();await selectCase(0);schedulePoll();}
}
guarded(init);
