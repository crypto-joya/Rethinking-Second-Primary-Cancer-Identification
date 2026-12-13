const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const test = require('node:test');
const path = require('node:path');

function page() {
  const elements = new Map();
  function element() {return {value:'',disabled:false,textContent:'',children:[],dataset:{},listeners:{},open:false,focus(){this.focused=true;},select(){this.selected=true;},addEventListener(name,handler){this.listeners[name]=handler;},showModal(){this.open=true;},close(){this.open=false;},reset(){},
    classList:{add(){},remove(){},toggle(){}},
    append(...items){this.children.push(...items);},replaceChildren(...items){this.children=items;}};}
  const context = vm.createContext({document: {getElementById(id) {
    if (!elements.has(id)) elements.set(id, element());
    return elements.get(id);
  },createElement:element,createTextNode:text=>({textContent:text}),querySelectorAll:()=>[]},
    Option:function(text,value){return {textContent:text,value};},
    confirm:()=>false,localStorage:{setItem(){},getItem(){return null;}},setTimeout,clearTimeout,console});
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../static/i18n.js'), 'utf8'), context);
  const code = fs.readFileSync(path.join(__dirname, '../static/app.js'), 'utf8');
  vm.runInContext(code.replace(/guarded\(init\);\s*$/, ''), context);
  vm.runInContext(`boot={methods:[{id:'E1_UI',calls:1}]};
    environment={connected:true};importInfo={total:2};
    $('method-select').value='E1_UI';$('model-select').value='local-model';`, context);
  return {context, elements, run: code => vm.runInContext(code, context)};
}

test('conflicting model verdict remains visible beside conflict warning in table and detail', () => {
  const p=page();
  p.run(`const conflict={index:0,patient_id:'SYNTHETIC',status:'classification_conflict',review_required:true,
    error:'结论冲突',final:{is_spc:true,SPC_type:1,Evidence_level:'A',reason:'No second primary cancer.'}};
    conflict.model_final=conflict.final;renderRows([conflict]);renderAssessment({},conflict);`);
  function text(element){return [element.textContent||'',...(element.children||[]).map(text)].join(' ');}
  assert.match(text(p.elements.get('case-rows')),/SPC（模型结论）.*结论冲突/);
  assert.match(text(p.elements.get('detail-assessment')),/SPC · 结论冲突（模型结论，待复核）/);
  assert.match(text(p.elements.get('detail-assessment')),/No second primary cancer\./);
});

test('single call loop recovery shows a bounded retry notice', () => {
  const p=page();
  p.run(`renderAssessment({}, {status:'success',final:{is_spc:false,SPC_type:0,reason:'Synthetic conclusion'},
    technical_recovery:{single_call:{maximum_retries:1,attempts:[{accepted:false,loop_guard:{threshold:2}},{accepted:true}]}}});`);
  function text(element){return [element.textContent||'',...(element.children||[]).map(text)].join(' ');}
  assert.match(text(p.elements.get('detail-assessment')),/Single call运行时重复检测已触发/);
  assert.match(text(p.elements.get('detail-assessment')),/最多重试一次/);
});

test('integrity displays case total, every inference stage and retry-inclusive cumulative time', () => {
  const p=page();
  p.run(`renderIntegrity({original_chars:20},{elapsed:90,stages:[
    {stage:'chronological_R0001',input_submitted:true,started_at:100,finished_at:125},
    {stage:'chronological_R0001_validation_retry_1',input_submitted:true,request_elapsed_seconds:35},
    {stage:'classification',input_submitted:true,total_duration:10000000000}]});`);
  function text(element){return [element.textContent||'',...(element.children||[]).map(text)].join(' ');}
  const rendered=text(p.elements.get('detail-integrity'));
  assert.match(rendered,/本例总耗时 1分 30\.00秒/);
  assert.match(rendered,/累计推理耗时（含重试） 1分 10\.00秒/);
  assert.match(rendered,/本阶段推理耗时 25\.00秒/);
  assert.match(rendered,/本阶段推理耗时 35\.00秒/);
  assert.match(rendered,/本阶段推理耗时 10\.00秒/);
});

test('inference timing distinguishes unrecorded time, zero duration and incomplete old totals', () => {
  const p=page();
  assert.equal(p.run('formatDuration(null)'), '—');
  assert.equal(p.run('formatDuration(0)'), '0.00秒');
  assert.equal(p.run('stageInferenceSeconds({started_at:10,finished_at:null})'), null);
  assert.equal(p.run('stageInferenceSeconds({total_duration:2000000000})'), 2);
  assert.equal(p.run('cumulativeInferenceTime([{input_submitted:true,total_duration:2000000000},{input_submitted:true},{input_submitted:false}])'),'已记录2.00秒（1/2次调用）');
  assert.equal(p.run('cumulativeInferenceTime([{input_submitted:false}])'),'—');
});

test('mixed duplicate JSON output retains a visible format-review warning', () => {
  const p=page();
  p.run(`renderAssessment({}, {status:'success',final:{is_spc:false,SPC_type:0,Evidence_level:'A',reason:'Synthetic unchanged result'},
    review_required:true,uncertainty_summary:'核对输出格式',output_format_review:{required:true,note:'原始说明文字已保留'}});
    renderIntegrity({original_chars:10},{stages:[{stage:'test',input_submitted:true,output_parsing:{json_object_count:2,identical_duplicates_removed:1,presentation_text_preserved:true}}]});`);
  function text(element){return [element.textContent||'',...(element.children||[]).map(text)].join(' ');}
  assert.match(text(p.elements.get('detail-assessment')),/输出格式待核查.*原始说明文字已保留/);
  assert.match(text(p.elements.get('detail-assessment')),/Synthetic unchanged result/);
  assert.match(text(p.elements.get('detail-integrity')),/JSON外说明文字 已保留完整原始响应 · 待核查/);
});

test('H0 unavailable grade stays a negative model result with separate review status', () => {
  const p=page();
  p.run(`currentRun={id:'synthetic',status:'completed',total:1,completed:1,success:0,failed:0,grade_unavailable:1,method:{name:'H0'},rows:[
    {index:0,patient_id:'SYNTHETIC',status:'grade_unavailable',review_required:true,grade_status:'unavailable',final:{is_spc:false,SPC_type:0,Evidence_level:'',reason:'No extracted events'}}]};
    renderRun();renderAssessment({}, {status:'grade_unavailable',grade_status:'unavailable',grade_note:'等级无法评定',final:currentRun.rows[0].final});`);
  function text(element){return [element.textContent||'',...(element.children||[]).map(text)].join(' ');}
  assert.match(p.elements.get('progress-count').textContent,/等级未评定 1/);
  assert.match(p.elements.get('progress-count').textContent,/推理失败 0/);
  assert.match(text(p.elements.get('case-rows')),/非SPC.*等级未评定.*无法评定/);
  assert.match(text(p.elements.get('detail-assessment')),/证据等级无法评定/);
});

test('normalized source locations and duplicate previews remain visibly distinct from final results', () => {
  const p=page();
  p.run(`renderAssessment({}, {status:'failure',error:'Original failure retained',extraction_preview:{note:'提取列表未完成',deduplication:{original_count:192,unique_count:2},tumors:[{site:'肺',histology:'',date:''}],evidence:[{quote:'“肺占位”待明确。',model_quote:'"肺占位“待明确。”',start:0,end:10,matched:true,purpose:'extraction',record_id:'R0001',match_method:'quote_whitespace_normalized'}]}});`);
  function text(element){return [element.textContent||'',...(element.children||[]).map(text)].join(' ');}
  const rendered=text(p.elements.get('detail-assessment'));
  assert.match(rendered,/Original failure retained/);
  assert.match(rendered,/提取列表未完成/);
  assert.match(rendered,/192条→2条/);
  assert.match(rendered,/引号\/空白归一化定位/);
  assert.match(rendered,/R0001/);
});

test('the model default is displayed while an explicit context overrides it', () => {
  const p=page();
  p.run(`environment.models=[{name:'deepseek-r1:32b',default_context:131072}];
    $('model-select').value='deepseek-r1:32b';showContextDefault();`);
  assert.equal(p.elements.get('num-ctx').placeholder,131072);
  assert.equal(p.run('Object.hasOwn(config().options,"num_ctx")'),false);
  p.run("$('num-ctx').value='65536'");
  assert.equal(p.run('config().options.num_ctx'),65536);
});

test('rule-based integrity shows local processing and no inference time', () => {
  const p=page();
  p.run(`renderIntegrity({original_chars:20},{conclusion_source:'regex_rules',processed_chars:20,submitted_chars:0,
    truncation:'local_regex_complete',elapsed:0.03,stages:[{stage:'Regex',execution_kind:'regex',input_submitted:false,rule_elapsed_seconds:0.02}]});`);
  function text(element){return [element.textContent||'',...(element.children||[]).map(text)].join(' ');}
  const rendered=text(p.elements.get('detail-integrity'));
  assert.match(rendered,/本地规则已处理字符数 20/);
  assert.match(rendered,/0次模型调用/);
  assert.match(rendered,/规则处理耗时 0\.02秒/);
  assert.match(rendered,/是 · 本地规则已处理完整病历/);
});

test('an E1 Python override remains visibly separate from the original model verdict and citation gap', () => {
 const p=page();p.run(`renderAssessment({}, {status:'evidence_incomplete',conclusion_source:'python_override',
  evidence_error:'模型没有有效引用',final:{is_spc:true,SPC_type:3,Evidence_level:'A',reason:'规则处理后的结论'},
  final_field_reconciliation:{original:{is_spc:false,SPC_type:0,reason:'模型原判'}},review_required:true});`);
 function text(element){return [element.textContent||'',...(element.children||[]).map(text)].join(' ');}
 const rendered=text(p.elements.get('detail-assessment'));
 assert.match(rendered,/Python 自动改判 · 模型原判 非 SPC/);
 assert.match(rendered,/规则校正等级 A（待复核）/);
 assert.doesNotMatch(rendered,/模型报告等级 A/);
 assert.match(rendered,/证据定位未完成/);
 assert.match(rendered,/规则处理后的结论/);
});

test('changing a column invalidates the previously confirmed dataset', () => {
  const p = page();p.run('updateReady()');
  assert.equal(p.elements.get('run-button').disabled, false);
  p.run('invalidateImport()');
  assert.equal(p.elements.get('run-button').disabled, true);
  assert.equal(p.run('importInfo'), null);
});

test('a failed column confirmation cannot leave old cases runnable', async () => {
  const p = page();p.run(`api=async()=>{throw Error('duplicate patient IDs')}`);
  await assert.rejects(p.run('confirmImport()'), /duplicate patient IDs/);
  assert.equal(p.run('importInfo'), null);
  assert.equal(p.elements.get('run-button').disabled, true);
});

test('a late confirmation response cannot restore an invalidated mapping', async () => {
  const p = page();p.run(`let finishConfirm;api=()=>new Promise(resolve=>{finishConfirm=resolve});`);
  const pending = p.run('confirmImport()');
  p.run(`invalidateImport();finishConfirm({total:99})`);
  await pending;
  assert.equal(p.run('importInfo'), null);
  assert.equal(p.elements.get('run-button').disabled, true);
});

test('repeated evidence sentences resolve by their original Unicode offsets', () => {
  const p = page();
  p.run(`let marks=[{textContent:'食管癌。',dataset:{start:'2',end:'6'}},
    {textContent:'食管癌。',dataset:{start:'15',end:'19'}}];`);
  assert.equal(p.run('evidenceMark(marks,{start:15,end:19}) === marks[1]'), true);
  assert.equal(p.run('evidenceMark(marks,{start:22,end:26})'), undefined);
});

test('first-time connection offers Gemma4 returned by the local server', async () => {
  const p=page();p.run(`$('ollama-url').value='http://127.0.0.1:11434';
    api=async()=>({connected:true,version:'0.40.16',server_url:'http://127.0.0.1:11434',
      models:[{name:'gemma4:31b',size:19424434885,supported:true,support_note:'Ollama原生模板'}]});`);
  await p.run('refreshEnvironment()');
  assert.equal(p.elements.get('model-select').value,'gemma4:31b');
  assert.equal(p.elements.get('model-select').children[0].disabled,false);
  assert.match(p.elements.get('model-connection-summary').textContent,/1个可选择/);
});

test('unavailable models remain visible with their reason', () => {
  const p=page();p.run(`environment={connected:true,version:'0.40.16',
    models:[{name:'other-model',supported:false,support_note:'模板尚未适配'}]};renderModelConnection();`);
  const item=p.elements.get('model-connection-list').children[0];
  assert.equal(item.children[0].textContent,'other-model');
  assert.match(item.children[1].textContent,/不可选择.*模板尚未适配/);
});

test('changing the server address prevents stale-model inference', () => {
  const p=page();p.run('updateReady();invalidateConnection();');
  assert.equal(p.elements.get('run-button').disabled,true);
  assert.match(p.elements.get('model-connection-summary').textContent,/重新检测/);
});

test('disconnected Ollama and an empty model list have different guidance', () => {
  const p=page();p.run(`environment={connected:false,error:'连接失败'};renderModelConnection();`);
  assert.match(p.elements.get('model-connection-summary').textContent,/未连接/);
  p.run(`environment={connected:true,version:'0.40.16',models:[]};renderModelConnection();`);
  assert.match(p.elements.get('model-connection-summary').textContent,/0个可选择/);
  assert.match(p.elements.get('model-connection-list').children[0].textContent,/模型列表为空/);
});

test('a valid classification with missing citations remains visible and explicitly incomplete', () => {
  const p=page();p.run(`$('filter').value='all';$('search').value='';
    renderRows([{index:0,patient_id:'SYNTHETIC',status:'evidence_incomplete',review_required:true,
      final:{is_spc:true,SPC_type:2,Evidence_level:'A',reason:'Synthetic classification'},original_chars:10,submitted_chars:10}]);`);
  const row=p.elements.get('case-rows').children[0];
  const labels=row.children[1].children.map(child=>child.textContent);
  assert.ok(labels.includes('SPC'));assert.ok(labels.includes('引用未完成'));assert.ok(!labels.includes('运行失败'));
});

test('batch progress counts citation incompleteness separately from full success and inference failure', () => {
  const p=page();p.run(`currentRun={id:'synthetic',status:'completed',method:{name:'E1 ui-1'},
    rows:[{index:0,patient_id:'SYNTHETIC',status:'evidence_incomplete',review_required:true,final:{is_spc:false,reason:'Synthetic'}}],
    total:1,completed:1,success:0,failed:0,evidence_incomplete:1,current_index:null};renderRun();`);
  assert.match(p.elements.get('progress-count').textContent,/完整成功\s*0.*引用未完成\s*1.*推理失败\s*0/);
  assert.equal(p.elements.get('stat-negative').textContent,'1');
});

test('a human-reviewed positive case counts as SPC in the table and batch', () => {
  const p=page();
  p.run(`currentRun={id:'synthetic',status:'completed',method:{name:'E1'},
    rows:[{index:0,patient_id:'SYNTHETIC',status:'reviewed',conclusion_source:'human',final:{is_spc:true,SPC_type:3}}],
    total:1,completed:1,success:0,failed:0,human_reviewed:1,current_index:null};renderRun();`);
  const labels=p.elements.get('case-rows').children[0].children[1].children.map(child=>child.textContent);
  assert.ok(labels.includes('SPC'));assert.ok(labels.includes('人工已复核'));
  assert.equal(p.elements.get('stat-positive').textContent,'1');
});

test('case library editor shows the selected case and searches its contents', () => {
 const p=page();p.run(`caseLibrary={revision:3,entries:[{origin:'builtin',card:{id:'CASE-1',source_case:'P_TEST',keywords:['白血病'],case_summary:'案例摘要',lesson:'判定边界'}}]};selectLibraryCase('CASE-1');`);
 assert.equal(p.elements.get('library-summary').value,'案例摘要');
 assert.equal(p.elements.get('library-lesson').value,'判定边界');
 assert.equal(p.elements.get('delete-library-case').disabled,false);
 p.run(`$('case-library-search').value='不存在';renderLibraryList()`);
 assert.equal(p.elements.get('case-library-list').children[0].textContent,'没有符合条件的案例。');
});

test('blue source clues show qualifiers without promoting a cancer mention to confirmed evidence', () => {
 const p=page();p.run(`renderAssessment({}, {status:'success',final:{is_spc:false,SPC_type:0,reason:'Synthetic result'},
  source_review_clues:[{cue:'tumor_mention',cue_context:['family','negated','uncertain','metastasis','postoperative'],
   record_id:'R0001',matched:true,quote:'父亲胃癌术后；本人未见肺癌，不除外转移。'}]});`);
 function text(element){return [element.textContent||'',...(element.children||[]).map(text)].join(' ');}
 const rendered=text(p.elements.get('detail-assessment'));
 assert.match(rendered,/原文引用/);
 assert.match(rendered,/肿瘤相关线索 · 含家族／亲属史 · 含否认／排除表述 · 含疑似／待排表述 · 含转移表述 · 含术后病史/);
 assert.match(rendered,/父亲胃癌术后；本人未见肺癌，不除外转移。/);
});

test('saving a case sends the selected ID and current library revision', async () => {
 const p=page();p.run(`caseLibrary={revision:3,entries:[{origin:'user',card:{id:'CASE-1',keywords:['旧词'],lesson:'旧内容'}}]};
 selectLibraryCase('CASE-1');$('library-keywords').value='新词，another phrase';$('library-lesson').value='新内容';
 let savedRequest;api=async(path,body)=>{savedRequest={path,body};return {revision:4,saved_id:'CASE-1',entries:[{origin:'user',card:body.card}]};};`);
 await p.run('saveLibraryCase({preventDefault(){}})');
 assert.equal(p.run('savedRequest.path'),'/api/case-library/CASE-1/save');
 assert.equal(p.run('savedRequest.body.revision'),3);
 assert.equal(p.run('savedRequest.body.card.keywords[1]'),'another phrase');
 assert.equal(p.run('caseLibrary.revision'),4);
});

test('canceling deletion makes no case-library or batch mutation request', async () => {
 const p=page();p.run(`let writes=0;api=async()=>{writes++};editingCaseId='CASE-1';`);
 await p.run(`deleteLibraryCase()`);
 await p.run(`deleteHistoryRun({id:'one',file_name:'synthetic.csv',total:1})`);
 assert.equal(p.run('writes'),0);
});

test('batch deletion targets only the chosen batch and preserves another selected batch', async () => {
 const p=page();p.run(`confirm=()=>true;currentRun={id:'other'};let mutations=[];
 api=async(path,body)=>{if(body)mutations.push({path,body});return body?{status:'deleted'}:[]};`);
 await p.run(`deleteHistoryRun({id:'one',file_name:'synthetic.csv',total:1})`);
 assert.equal(p.run('mutations.length'),1);
 assert.equal(p.run('mutations[0].path'),'/api/runs/one/delete');
 assert.equal(p.run('mutations[0].body.confirm_id'),'one');
 assert.equal(p.run('currentRun.id'),'other');
});

test('history disables deletion for a running batch and exposes restore for deleted batches', async () => {
 const p=page();p.run(`let historyWrites=[];api=async(path,body)=>{if(body){historyWrites.push(path);return {status:'restored'};}
 return [{id:'one',file_name:'synthetic.csv',total:1,created_at:'2026-11-20',deleted_at:'2026-11-20',status:'running',method:{name:'E1'}}]};`);
 await p.run('showHistory(false)');
 const buttons=p.elements.get('history-list').children[0].children[1].children;
 assert.equal(buttons[1].disabled,true);
 await p.run('showHistory(true)');
 const restore=p.elements.get('history-list').children[0].children[1].children[0];
 await restore.listeners.click();
 assert.equal(p.run('historyWrites[0]'),'/api/runs/one/restore');
});

test('a removed library case is not silently republished when opening its old human review', async () => {
 const p=page();p.run(`currentRun={id:'one'};selectedIndex=0;
 selectedDetail={case:{patient_id:'P_TEST',timeline_text:'虚构原文。'},result:{case_library_member:false,
 human_review:{revision:1,spans:[],final:{is_spc:true,SPC_type:3,Evidence_level:'B',reason:'人工理由'},experience_card:{id:'OLD',keywords:['旧词'],lesson:'旧内容'}}}};
 api=async()=>({entries:[]});`);
 await p.run('openHumanReview()');
 assert.equal(p.elements.get('review-publish').checked,false);
});

test('canceling system trash never submits a mutation', async () => {
 const p=page();p.run(`let writes=0;api=async()=>{writes++};`);
 await p.run(`trashHistoryRun({id:'one',file_name:'synthetic.csv',total:1})`);
 assert.equal(p.run('writes'),0);
});

test('deleted batch exposes trash and confirmed action names only that batch', async () => {
 const p=page();p.run(`let requests=[];let prompt='';confirm=text=>{prompt=text;return true;};
 api=async(path,body)=>{if(body){requests.push({path,body});return {status:'trashed'};}
 return [{id:'one',file_name:'synthetic.csv',total:1,deleted_at:'2026-11-20',method:{name:'E1'}}]};`);
 await p.run('showHistory(true)');
 const actions=p.elements.get('history-list').children[0].children[1].children;
 assert.equal(actions[1].textContent,'移到废纸篓');
 await actions[1].listeners.click();
 assert.equal(p.run('requests.length'),1);
 assert.equal(p.run('requests[0].path'),'/api/runs/one/trash');
 assert.equal(p.run('requests[0].body.confirm_id'),'one');
 assert.match(p.run('prompt'),/编号one/);
 assert.match(p.run('prompt'),/无法在工作台中恢复/);
});

test('trash errors remain visible and do not claim successful removal', async () => {
 const p=page();p.run(`confirm=()=>true;api=async()=>{throw Error('系统拒绝移动')};`);
 await p.run(`historyGuarded(()=>trashHistoryRun({id:'one',file_name:'synthetic.csv',total:1}))`);
 assert.match(p.elements.get('history-error').textContent,/系统拒绝移动/);
});

test('deleted history reveals the selected folder without sending a delete request', async () => {
 const p=page();p.run(`let calls=[];api=async(path,body)=>{if(body){calls.push(path);return {status:'revealed'};}
 return [{id:'one',folder_path:'/tmp/synthetic/one',file_name:'synthetic.csv',total:1,deleted_at:'2026-11-20',method:{name:'E1'}}]};`);
 await p.run('showHistory(true)');
 const actions=p.elements.get('history-list').children[0].children[1].children;
 assert.equal(actions[2].textContent,'显示文件夹位置');
 await actions[2].listeners.click();
 assert.equal(p.run('calls.length'),1);
 assert.equal(p.run('calls[0]'),'/api/runs/one/reveal');
});

test('history refresh retains deleted view after a manual folder removal', async () => {
 const p=page();p.run('setupEvents();historyDeleted=true;let fetched=[];api=async path=>{fetched.push(path);return []};');
 await p.elements.get('refresh-history').listeners.click();
 assert.equal(p.run('fetched[0]'),'/api/deleted-runs');
 assert.equal(p.elements.get('history-list').children[0].textContent,'没有已删除的批次。');
});

test('folder path is immediately available even while Finder request is pending', async () => {
 const p=page();p.run(`let finishReveal;api=()=>new Promise(resolve=>{finishReveal=resolve});`);
 const pending=p.run(`revealDeletedRun({id:'one',file_name:'synthetic.csv',folder_path:'/tmp/synthetic/one'})`);
 assert.equal(p.elements.get('history-folder-path').value,'/tmp/synthetic/one');
 assert.match(p.elements.get('history-location-status').textContent,/正在请求/);
 p.run(`finishReveal({status:'open_requested'})`);await pending;
 assert.match(p.elements.get('history-location-status').textContent,/如没有窗口/);
});

test('failed Finder request keeps the full path and manual instructions visible', async () => {
 const p=page();p.run(`api=async()=>{throw Error('无法打开访达')};`);
 await p.run(`revealDeletedRun({id:'one',file_name:'synthetic.csv',folder_path:'/tmp/synthetic/one'})`);
 assert.equal(p.elements.get('history-folder-path').value,'/tmp/synthetic/one');
 assert.match(p.elements.get('history-location-status').textContent,/复制下方完整路径/);
});

test('path copy works and clipboard denial falls back to selecting the path', async () => {
 const p=page();p.run(`let copied='';navigator={clipboard:{writeText:async value=>{copied=value}}};$('history-folder-path').value='/tmp/synthetic/one';`);
 await p.run('copyHistoryFolderPath()');assert.equal(p.run('copied'),'/tmp/synthetic/one');
 p.run(`navigator.clipboard.writeText=async()=>{throw Error('denied')}`);
 await p.run('copyHistoryFolderPath()');assert.equal(p.elements.get('history-folder-path').selected,true);
 assert.match(p.elements.get('history-location-status').textContent,/Command\+C/);
});

test('source review shows the source record and the matching tumor summary ID', () => {
  const p=page();
  p.run(`renderAssessment({}, {
    events:[
      {record_id:'R001',tumor_id:'Z3',tumor_display_id:'Z1',site:'食管',histology:'鳞癌'},
      {record_id:'R001',tumor_id:'Z2',site:'肺',histology:'腺癌'},
      {record_id:'R003',tumor_id:'Z3',site:'食管',histology:'鳞癌'},
      {record_id:'R004',tumor_id:'Z4',site:'肝'}
    ],
    tumors:[
      {tumor_id:'Z3',tumor_display_id:'Z1',site:'食管',histology:'鳞癌'},
      {tumor_id:'Z2',site:'肺',histology:'腺癌'}
    ]
  })`);
  const [events,tumors]=p.elements.get('detail-assessment').children;
  assert.deepEqual(events.children.slice(1).map(card=>card.children[0].textContent),[
    '病历 R001 · 肿瘤 Z1 · 食管 · 鳞癌',
    '病历 R001 · 肿瘤 Z2 · 肺 · 腺癌',
    '病历 R003 · 肿瘤 Z1 · 食管 · 鳞癌',
    '病历 R004 · 肝'
  ]);
  assert.equal(tumors.children[1].children[0].textContent,'Z1 食管 · 鳞癌');
});

test('the only case-library toggle controls both C3 enhancement and the saved card source', () => {
 const p=page();
 for(const enabled of [false,true]){
  p.run(`$('use-builtin-experience').checked=${enabled}`);
  const config=p.run('config()');
  assert.equal(config.method,'E1');
  assert.equal(config.use_builtin_experience,enabled);
  assert.equal(config.patient_inventory,enabled);
  assert.equal(config.python_override,false);
  assert.equal(Object.hasOwn(config,'experience_cards'),false);
 }
});

test('batch history sorts by creation time rather than list position or deletion time', () => {
 const p=page();
 const sorted=p.run(`sortRuns([
  {id:'later',created_at:'2026-12-01T09:00:00Z'},
  {id:'older',created_at:'2026-11-25T23:00:00Z',deleted_at:'2026-12-12T00:00:00Z'},
  {id:'newest',created_at:'2026-12-01T05:00:00-05:00'}
 ]).map(item=>item.id).join(',')`);
 assert.equal(sorted,'newest,later,older');
});

test('English input verification preserves a Chinese model reason verbatim', () => {
 const p=page();
 p.run(`uiLanguage='en';renderRows([{index:0,patient_id:'P',status:'success',
   truncation:'verified_complete',final:{is_spc:false,reason:'模型'}}]);`);
 const cells=p.elements.get('case-rows').children[0].children;
 assert.equal(cells[4].textContent,'Yes · Exact verification');
 assert.equal(cells[5].textContent,'模型');
});

test('English card translation is read-only and the original card remains editable in Chinese', async () => {
 const p=page();
 await p.run(`uiLanguage='en';
  const card={id:'LOCAL',title:'标题',keywords:['原词'],lesson:'原始指南'};
  caseLibrary={entries:[{card}]};editingCaseId=card.id;
  api=async()=>({title:'English title',keywords:['Keyword'],lesson:'English guidance'});
  showCardTranslation(card);`);
 assert.equal(p.elements.get('library-lesson').value,'English guidance');
 assert.equal(p.elements.get('save-library-case').disabled,true);
 p.run(`uiLanguage='zh';selectLibraryCase('LOCAL');`);
 assert.equal(p.elements.get('library-lesson').value,'原始指南');
 assert.equal(p.elements.get('save-library-case').disabled,false);
});
