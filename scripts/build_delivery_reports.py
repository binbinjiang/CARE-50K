"""Build the three final CARE-50K DOCX files after report_diagrams.cjs."""
from pathlib import Path
import json,csv,hashlib,zipfile
from docx import Document
from docx.shared import Pt,Cm,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH as A,WD_TAB_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT

R=Path('reports')
W=R/'word'
def load(name):return json.loads((R/(name+'.json')).read_text(encoding='utf8'))
M=load('fusion_metrics')
L=load('fusion_lock')
assert M['metrics']['fusion']['3']==4367 and M['numerical_pass'] and not M['midterm_split_verified']
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in L['files'].items())
assert hashlib.sha256(Path('predictions/fusion/0-5007.json').read_bytes()).hexdigest()==M['hash']
with (R/'fusion_test.csv').open() as f:paired=list(csv.DictReader(f))
assert len(paired)==5007 and all(r['previous']==r['fresh_base'] for r in paired)
for k in (1,3,5,10):
    def hit(r,field):return 0<int(r[field])<=k
    delta=[int(hit(r,'fusion'))-int(hit(r,'previous')) for r in paired]
    assert sum(hit(r,'fusion') for r in paired)==M['metrics']['fusion'][str(k)]
    assert delta.count(1)==M['vs_previous'][str(k)]['gained'] and delta.count(-1)==M['vs_previous'][str(k)]['lost']
gained=[int(r['idx']) for r in paired if 0<int(r['fusion'])<=3 and not 0<int(r['previous'])<=3]
assert gained==[3588,4150]
with zipfile.ZipFile('predictions/fusion_evidence.zip') as z:
    main=json.loads(z.read('fusion_test_base.json'))['answer']
    assert all(len(main[i]['answer'])==2 for i in gained)
    fused=json.loads(Path('predictions/fusion/0-5007.json').read_bytes())['answer']
    assert all(set(a['answer'][:3])<=set(b['answer'][:3]) for a,b in zip(main,fused))
with (R/'fusion_validation.csv').open() as f:confirm=list(csv.DictReader(f))
assert len(confirm)==4001
for k,v in L['confirm'].items():
    for j in (1,3,5,10):assert sum(0<int(r[k])<=j for r in confirm)==v[str(j)]
B='194F89';T='007173';N='17365A';D='203448';S='4B647B'
font='Microsoft YaHei'
def elem(name,**kw):
    e=OxmlElement('w:'+name)
    for k,v in kw.items():e.set(qn('w:'+k),str(v))
    return e
def style(o,size=11,bold=False,color=D):
    o.font.name=font;o.font.size=Pt(size);o.font.bold=bold;o.font.color.rgb=RGBColor.from_string(color)
    f=o._element.get_or_add_rPr().rFonts
    for key in list(f.attrib):
        if 'theme' in key.lower():del f.attrib[key]
    f.set(qn('w:eastAsia'),font)
    return o
def run(p,s,n=11,b=False,c=D):return style(p.add_run(str(s)),n,b,c)
def fmt(p,pre=0,post=6,line=19,al=0,keep=False):
    pf=p.paragraph_format;pf.space_before=Pt(pre);pf.space_after=Pt(post);pf.line_spacing=Pt(line) if line else 1.0
    pf.keep_with_next=keep;pf.keep_together=True;pf.alignment=al
    p._p.get_or_add_pPr().append(elem('snapToGrid',val=0))
    return p
def para(s,n=11,c=D,b=False,pre=0,post=6,line=19,al=0,keep=False):
    q=fmt(doc.add_paragraph(),pre,post,line,al,keep)
    for i,part in enumerate(s.split('**')):
        if part:run(q,part,n,b or i%2==1,N if i%2 else c)
    return q
def h(s):
    q=fmt(doc.add_paragraph(style='Heading 2'),9,5,23,0,True);run(q,s,13.5,True,B)
def page(s):
    q=fmt(doc.add_paragraph(style='Heading 1'),0,12,32,0,True)
    q.paragraph_format.page_break_before=True;run(q,s,18,True,B)
    box=elem('pBdr');box.append(elem('bottom',val='single',sz=8,space=5,color='BBD3E7'));q._p.get_or_add_pPr().append(box)
def lead(s):para(s,11.5,N,False,0,9,21)
def note(s):para(s,9.3,S,False,5,4,15)
def src(s):para('依据　'+s,8.8,S,False,9,0,14)
def pic(name,caption='',width=16):
    q=fmt(doc.add_paragraph(),4,2,0,1,True)
    sh=q.add_run().add_picture(str(W/'figures'/(name+'.png')),width=Cm(width))
    sh._inline.docPr.set('descr',caption or 'CARE-50K 单步逆合成示意')
    if caption:para(caption,9.2,S,False,2,7,15,1)
def table(widths,rows,num=(),em=(),size=10,spacing=16,pad=85):
    tb=doc.add_table(rows=0,cols=len(widths));tb.autofit=False;tb.alignment=WD_TABLE_ALIGNMENT.CENTER
    prop=tb._tbl.tblPr
    borders=elem('tblBorders')
    for side in ['top','bottom','left','right','insideH','insideV']:
        borders.append(elem(side,val='single',sz=5,color='C6D7E7'))
    prop.append(borders);mm=elem('tblCellMar')
    for side in ['top','bottom','left','right']:mm.append(elem(side,w=pad if side in ('top','bottom') else 95,type='dxa'))
    prop.append(mm)
    for co,w in zip(tb.columns,widths):co.width=Cm(16*w/sum(widths))
    for i,vals in enumerate(rows):
        assert len(vals)==len(widths)
        row=tb.add_row();tr=row._tr.get_or_add_trPr();tr.append(elem('cantSplit'))
        if not i:tr.append(elem('tblHeader',val=1))
        for j,(cell,text,w) in enumerate(zip(row.cells,vals,widths)):
            cell.width=Cm(16*w/sum(widths));cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            cell._tc.get_or_add_tcPr().append(elem('shd',fill=B if not i else ('DFF2EF' if i in em else ('F0F5FA' if i%2==0 else 'FFFFFF'))))
            q=fmt(cell.paragraphs[0],0,0,spacing,2 if j in num else 0,not i)
            run(q,text,size,i==0 or i in em,'FFFFFF' if i==0 else (T if i in em else D))
def cover(i,title,period,focus,summary,contents):
    global doc,filename
    doc=Document();filename=W/f'stage{i}_{title}.docx'
    doc.core_properties.title='CARE-50K '+title
    doc.core_properties.author='CARE-50K'
    sec=doc.sections[0];sec.page_width=Cm(21);sec.page_height=Cm(29.7)
    sec.left_margin=sec.right_margin=Cm(2.45);sec.top_margin=Cm(2.35);sec.bottom_margin=Cm(2.25)
    sec.header_distance=Cm(1.25);sec.footer_distance=Cm(1.22)
    sec.different_first_page_header_footer=True
    for a in ['Normal','Heading 1','Heading 2','Title']:style(doc.styles[a])
    for ishead,obj in [(True,sec.header),(False,sec.footer)]:
        q=fmt(obj.paragraphs[0],0,0,15);q.paragraph_format.tab_stops.add_tab_stop(Cm(16),WD_TAB_ALIGNMENT.RIGHT)
        run(q,'CARE-50K    /    类别感知单步逆合成' if ishead else 'USPTO-50K    /    已知反应类别',9,ishead,B if ishead else S)
        run(q,'\t'+('阶段'+'一二三'[i-1]+'    '+title if ishead else ''),9,True,T)
        if not ishead:
            q._p.append(elem('fldSimple',instr='PAGE'))
    pic('cover_graphic',width=15.2)
    para('CARE-50K     /     阶段'+'一二三'[i-1]+'     /     '+period,11,T,True,13,2,22,1,True)
    q=fmt(doc.add_paragraph(style='Title'),2,6,46,1,True);run(q,title,29,True,B)
    para('面向 USPTO-50K 的类别感知单步逆合成预测与可信评测系统',11.5,S,False,2,18,22,1)
    para(focus,15,N,True,4,6,26)
    lead(summary)
    table([3.4,12.6],[['阅读指引','本阶段关注的问题']]+contents,size=10.2,pad=110)
    note('统一评价标准　已知反应类别，固定 5007 条测试样本，以前三组候选中是否出现完整正确的反应物集合为准。')
def save():
    import sys
    if len(sys.argv)>1 and not filename.name.startswith("stage"+sys.argv[1]): return
    doc.save(filename)
    print(filename)
cover(1,'开题报告','2026 年 11 月上旬','研究问题与验收目标',
'给定目标产物和反应类别，我们能否用前三组候选准确覆盖真实反应物？历史记录为 **4180 / 5007**，距离最低要求还差 **49 条**。研究首先统一评测方法，再检验候选排序和模型训练能否缩小差距。',
[['问题定义','怎样判断一组反应物是否正确，怎样计算最低命中数？'],['技术路线','如何把候选生成与评分分离，区分不同预测来源？'],['实施计划','如何安排对照实验，控制数据泄漏与复现风险？']])
page('1　研究问题与验收标准')
lead('同一个产物往往有多条可能的合成路线。本项目考察模型能否在有限的候选名额内找回数据集中记录的完整前体集合。')
h('1.1　为什么采用 Top-3')
para('只考察首选会忽略有价值的备选路线，候选过多又会增加人工核查成本。我们把前三组候选作为主要评价范围，同时记录 Top-1、Top-5 和 Top-10，分别观察首选质量与较长列表的覆盖能力。')
para('例如，若参考答案包含 A 和 B，候选 B 与 A 的组合也算正确。只含 A、额外含 C，或立体化学与参考不一致，都判为错误。每条样本在同一指标下至多计一次命中。')
h('1.2　最低需要命中多少条')
table([4.2,5.2,6.6],[['项目','协议规定','判定方法'],['测试范围','USPTO-50K，类别已知','保留全部 5007 行'],['主要指标','Top-3 严格高于 84.46%','至少命中 4229 条'],['对照一','MEGAN 文献值 82.0%','相对提升须严格超过 3%'],['对照二','GraphRetro 文献值 81.5%','相对提升须严格超过 3%'],['历史参照','4180 / 5007，约 83.483%','达到最低要求需多命中 49 条']],em=(2,))
h('1.3　从原始计数判定')
para('相对提升按（当前准确率 ÷ 对照准确率 − 1）× 100% 计算。以较高的 MEGAN 为准，82.0% × 1.03 = 84.46%。将 5007 乘以 0.8446 得到 4228.9122，因此 4229 是满足严格不等式的最小整数。')
para('历史基线来自既有记录。原始划分、真值与逐条预测尚未齐备，现阶段只能比较汇总数字。后续需核对样本身份和评分程序，才能解释逐条改善情况。')
src('evaluation_protocol.yaml 中的 primary_dataset、baselines 和 acceptance；项目执行计划 EXECUTION_PLAN_V2.md。')
page('2　技术路线与实验设计')
lead('我们选用公开的 UAlign 类别条件模型作为起点，分别建立候选生成和评分流程。评分真值只进入评测环节。')
pic('proposal_flow','图 1　拟建评测流程。预测固定后，再按行号关联对应的参考反应物。')
h('2.1　固定输入与计分规则')
para('模型接收产物的 SMILES 表示及反应类别。构图前去除原子映射编号，避免映射顺序影响输入。评分时，预测与真值经过同一套分子规范化处理，忽略片段排列，保留立体化学和电荷。')
para('主指标直接读取最终列表的前三个位置。无效候选占位并判错。另行计算去重结果，检查重复候选是否改变结论。所有预测保留行号、类别和原始顺序，便于定位差异。')
h('2.2　依次检验三项假设')
table([3.8,6.6,5.6],[['假设','实验对照','支持假设的证据'],['排序有改进空间','固定候选，比较原始排序与加入化学特征的排序','在验证集找回更多前三名命中'],['表示可以迁移','固定解码条件，对比官方权重和训练集微调权重','验证集完整反应物命中增加'],['多视图可能互补','改变原子读取起点，比较单路输出与融合结果','检查新增命中、丢失命中及额外计算成本']],size=10.1)
h('2.3　区分成果来源')
para('作者预计算预测用于评测复核。自有模型需另交训练日志、更新后的参数和独立输出。即使两个结果接近，也须分别标明来源，避免把公开结果归为本项目训练成果。')
src('CODEX_MASTER_PROMPT_V2.md；evaluation_protocol.yaml 中的 research_integrity。')
page('3　进度安排与风险控制')
lead('先验证“同一条记录能否得到同一个分数”，再研究“哪项改动带来额外命中”。每一步都要留下可复核的输入、输出和判断依据。')
h('3.1　阶段任务与验收材料')
table([3,5.4,7.6],[['计划周期','主要工作','完成标志'],['第 1 周','冻结协议与数据来源','记录上游版本、文件清单和哈希值'],['第 2 周','核查样本与评分实现','逐行比对索引、产物、反应类别，核对两套评测器'],['第 3 周','复现公开预测并做重排消融','提交前三名及前十名计数、消融结果和错误样本分析'],['第 4 周起','训练、验证与独立推理','保留自有权重，冻结方案后评分，提交逐样本对照和结题报告']])
h('3.2　可能影响结论的问题')
table([4,5,7],[['风险','影响','预防与处置'],['专利编号重复','不同反应可能被合并','以测试行号为主键，保留原始编号'],['规范化实现不一致','等价分子可能被误判','预测与真值共用后端，逐行检查分歧'],['重复使用测试标签','高估实际泛化能力','仅用训练集更新参数，用验证集选方案'],['历史资料缺失','无法证明划分相同','单列汇总参照，保留未核验事项'],['新模块替换正确候选','主指标可能下降','统计得失并保留原模型，检验限制重排范围的方案']])
h('3.3　中期要回答的问题')
para('中期报告将分别说明公开预测能否稳定复算、化学先验能否改善候选排序，以及还需要哪些训练和推理工作。若排序实验未产生增益，就保留负面结果并转向模型表示与训练。')
src('EXECUTION_PLAN_V2.md；TASKS_V2.md；评分入口 src/evaluate_top3.py。')
save()
cover(2,'中期报告','2026 年 11 月中下旬','公开预测复现与候选重排实验',
'在固定的 5007 条测试样本上，UAlign 作者发布的预测命中 **4351 条（86.90%）**。加入化学先验后，前三名命中数没有增加。下一阶段转向训练自己的模型，并检验第二种产物视图能否提供互补候选。',
[['数据审计','为何要用行号对齐，两种评测实现是否一致？'],['候选重排','固定候选时，化学先验能否改善前三名排序？'],['路线调整','怎样从复现公开预测推进到自有模型独立推理？']])
page('1　公开预测能否稳定复算')
lead('开题阶段确定的最低要求是 4229 / 5007。公开预测复算结果高出 122 条，证明这套候选在既定评分规则下达到数值要求。自有权重的训练和独立推理仍待完成。')
h('1.1　先对齐记录，再比较反应物')
para('我们核对了原始测试表、规范化测试表、公开预测、权重和分词器的 SHA-256。公开预测的查询字段同时包含产物和参考反应物，评测时分开处理。后续独立推理只提供产物及反应类别。')
table([4.2,5.1,6.7],[['审计项','实测结果','处理方式'],['测试范围','5007 行，全部保留','索引从 0 到 5006，按行追踪'],['专利编号','4196 个不同编号','586 个编号重复，单个最多出现 9 次'],['产物字符串','5003 个不同产物','8 行涉及重复产物，保留原顺序'],['对齐检查','5007 / 5007 一致','核对索引、查询、类别和专利编号'],['候选与分数','每行 10 组候选及分数','记录首个正确名次，保留重复项']])
h('1.2　两种实现与两种候选处理方式')
para('Windows 下原生 RDKit 受限，项目使用 RDKit.js 2026.09.2 统一处理真值与候选。规范化时移除原子映射、统一片段次序，保留电荷及立体信息。整体处理与逐片段处理给出相同的汇总结果。')
table([7,3.5,5.5],[['处理方式','Top-3 命中','用途'],['公开评测逻辑的本地移植','4351','复核作者发布结果'],['统一评测器，按原位置计分','4351','主口径，逐条差异为 0'],['移除重复候选再取前三','4353','敏感性分析，不替代主结果']],num=(1,),em=(2,))
note('历史参照为 4180 条。原始划分尚未核验，因此两份汇总数字的差距不能解释为逐样本净改善。')
src('reports/data_consistency_audit.json、evaluator_consistency.json、protocol_robustness.json。')
page('2　化学先验能否改善排序')
lead('前十名中有 4762 条命中，前三名中有 4351 条。两者相差 411 条。这些样本给出了固定候选池内可以争取的空间。')
pic('midterm_coverage','图 1　按首个正确候选的名次划分公开预测。四组互斥，合计 5007 条。')
h('2.1　重排器及数据来源')
para('我们固定公开候选，用 LightGBM LambdaRank 学习同一产物下的候选顺序。训练材料来自公开发布的 USPTO-MIT 和 USPTO-FULL 预测，按发布顺序将 47995 条划为 38396 条训练、9599 条验证。USPTO-50K 测试标签仅用于评分。')
h('2.2　逐组加入特征')
table([5.6,3.4,3.4,3.6],[['输入特征','验证命中','测试命中','测试净变化'],['原始候选顺序','6318','4351','参照'],['仅模型分数','6318','4346','−5'],['增加元素组成与电荷','6318','4351','0'],['再增加分子结构特征','6318','4351','0']],num=(1,2,3))
note('表中均为 Top-3 命中数。验证集与测试集的来源、分母不同，变化量只在同一列内比较。')
h('2.3　哪些结论得到支持')
para('仅按模型分数学习的重排器命中 4346 条（86.80%），高于最低要求 117 条，但低于原始顺序 5 条。引入原子数差、元素组成、电荷和结构特征后，命中数回到 4351，未超过对照。')
para('三组模型的最佳迭代次数依次为 2、1、1。当前材料没有显示出额外化学特征的稳定收益，不能据此排除其他训练数据或重排方法。')
src('reports/rerank_ablation.json、rerank_test_metrics.json、ualign_official_evaluator.json。')
page('3　从候选重排转向模型训练')
lead('固定候选的重排有两个限制。它无法补充原列表中缺少的正确答案，也可能让已经命中的样本跌出前三名。下一阶段要同时记录找回了多少条、又丢失了多少条。')
h('3.1　分析正确候选落后的原因')
para('对正确答案位于第 4–10 名的 411 条记录，首选与正确候选之间的模型分数差中位数为 4.01，下四分位数为 2.87，上四分位数为 5.75。较大的分差表明，若只调整排序，需要有足够强的额外信号才能改变名次。')
para('另有 245 条的正确答案未出现在前十名。单纯重排无法覆盖这些样本。我们将尝试让同一产物以另一种原子顺序进入模型，再观察候选集合能否相互补充。')
h('3.2　下一阶段对照设计')
table([3.8,6.3,5.9],[['研究步骤','控制变量与改动','预定判断依据'],['微调生成模型','固定架构和类别输入，用训练集更新部分参数','在相同验证样本上比较独立解码结果'],['适配原子表示','冻结主模型，加入类别与分子上下文信息','比较模块启用与关闭后的命中数'],['改变视图','固定产物分子，改变原子读取起点','比较单视图和双视图的候选覆盖'],['保护原有命中','限制跨段替换，候选不足时补位','检查每条样本的前三名保留情况']])
h('3.3　交付前仍需补足的证据')
para('训练和推理需要可用的 GPU 环境。完成后应提交可加载权重、训练记录、验证决策和 5007 条独立预测。测试集固定，不能根据测试命中情况回头选择参数。')
para('开题时引用的历史划分和原评分实现仍缺失。MEGAN 与 GraphRetro 暂按协议中的文献数值比较。两项证据限制须在结题报告中保留。')
src('reports/originality_report.md、data_manifest.md；evaluation_protocol.yaml。')
save()
cover(3,'结题报告','2026 年 12 月','双视图分段融合模型的独立评测',
'在已知反应类别的 USPTO-50K 测试集上，最终模型命中 **4367 / 5007（87.22%）**，高出最低要求 **138 条**。主模型原有的 4365 条 Top-3 命中全部保留，新增 2 条。Top-10 净增 33 条。',
[['验收与来源','第 1 节区分历史参照、公开预测和两次独立推理。'],['架构与方法','第 2–4 节说明双视图、原子门控和分段融合。'],['消融与决策','第 5–6 节说明如何选权重，以及为何保留前三名。'],['结果与复核','第 7–8 节核对逐样本变化、验收边界与交付文件。']])
page('1　最终模型达到数值验收标准')
lead('本项目交付双视图分段融合模型。两个分支共享经本项目微调的 UAlign 骨干，第二个分支加载独立训练的原子适配器。冻结配置后，我们对全部 5007 条测试记录重新生成候选，再与参考反应物比对。')
h('1.1　验收条件逐项核对')
table([4.7,5.1,6.2],[['验收项目','要求','实测结果'],['Top-3 精确匹配率','严格高于 84.46%','4367 / 5007，87.22%'],['最低命中数','至少 4229 条','超过门槛 138 条'],['相对 MEGAN','相对 82.0% 提升 > 3%','相对提升 6.36%'],['相对 GraphRetro','相对 81.5% 提升 > 3%','相对提升 7.02%'],['保护原有 Top-3','保留主分支已命中样本','新增 2 条，丢失 0 条']],em=(1,5))
note('相对提升以未舍入的准确率除以文献基线后减 1。两项对照均使用协议指定的文献值，尚未在同一划分上独立复现两种方法。')
h('1.2　不同阶段的结果来自哪里')
table([3.4,6.3,2.9,3.4],[['阶段','数据或模型来源','命中数','Top-3'],['开题参照','既有历史记录，原划分待核验','4180','83.483%'],['中期复核','UAlign 作者预计算预测','4351','86.90%'],['中期消融','仅按分数重排公开候选','4346','86.80%'],['结题对照','自有微调权重，单分支推理','4365','87.18%'],['最终交付','双视图分段融合，独立推理','4367','87.22%']],num=(2,3),em=(5,))
h('1.3　项目创新与结论边界')
para('我们在公开骨干上加入类别门控原子适配器，用两个确定性的原子读取视图产生候选，再按名次分段融合。三项改动分别针对原子表示、候选多样性和已有命中的保留。')
para('项目通过固定测试表上的数值验收。历史原始划分和评分实现尚未补齐，不能据此确认历史基线与本次测试划分逐行一致。后文的逐条增减均以同一测试表上的单分支模型为对照。')
src('evaluation_protocol.yaml；reports/metrics_summary.json、our_model_metrics.json、fusion_metrics.json。')
page('2　双视图模型如何产生候选')
lead('两路输入描述同一个分子。主分支保留原有的读取顺序，适配分支从另一端读取原子并调整其特征。两路各自生成反应物，再合并候选。')
pic('fusion_architecture','图 1　最终推理架构。蓝色为主分支，绿色为适配分支，橙色圆点标示读取起点。',15.3)
h('2.1　改变读取顺序，保持分子身份')
para('主分支使用规范 SMILES。对单连通产物，适配分支从与规范起点图距离最远的原子之一重新生成 SMILES。多片段产物沿用标准视图。两路均移除原子映射，反应类别单独提供。')
h('2.2　保持解码条件一致')
para('两路都用束宽 10、最大生成长度 400 的解码器。每路内部先合并等价候选，再将两路结果按反应物集合对齐。计算代价是每个产物需要两次束搜索。')
src('scripts/fusion_decode.py、gpu_decode.py、fusion_rank.py；冻结配置 reports/fusion_lock.json。')
page('3　类别门控如何修正原子特征')
lead('图编码器已经包含反应类别信息。新增模块进一步结合单个原子偏离分子平均表示的程度，学习每个特征通道应当保留多少修正量。')
pic('fusion_gate','图 2　原子适配器。修正量在进入解码器交叉注意力之前加入，填充位置不参与计算。')
h('3.1　分子内部的相对特征')
para('对每个原子的 512 维向量 h，先做层归一化并投影至 32 维，得到 z。对同一分子的有效原子求均值 μ。用 z − μ 表示局部偏差，经线性变换后与反应类别嵌入相加，最后通过 Sigmoid 得到门控向量 g。')
para('将 g 与 SiLU(z) 逐元素相乘，再映射回 512 维得到 Δh。输出为 h′ = h + Δh。上投影权重从零开始，初始输出与原模型一致。门控表示通道权重，不能直接解释为原子属于反应中心的概率。')
h('3.2　两次训练分别更新哪些参数')
table([3,6.6,6.4],[['环节','冻结与更新范围','训练配置'],['主模型微调','冻结图编码器和批归一化统计量，更新解码器、词嵌入及输出层','Adam，峰值学习率 1×10⁻⁶，线性预热，1 轮'],['适配器训练','冻结微调模型全部参数，仅训练新增的 35232 个参数','AdamW，初始学习率 3×10⁻⁴，余弦衰减，1 轮']],size=9.8)
note('两次训练各用 40004 条样本，批量 48，共 834 批，增强概率 0.5，种子 2026。主模型 304 个状态张量中有 149 个变化，图编码器变化为 0。')
src('reports/our_finetune_log.json、transfer_audit.json；models/atom_adapter/training.json。')
page('4　分段融合如何保护原有命中')
lead('中期实验表明，重新排序可能把正确候选挤出前三名。最终方案允许在前三名内改变首选，但保留已有成员。对于主分支不足三项的列表，另一分支可以补足空位。')
h('4.1　归一化两路候选分数')
para('两路对数分数的尺度可能不同。每一路先从候选分数减去该路最高分，再取指数。这样首选支持度为 1，未在该路出现的候选支持度为 0。对同一候选，记主路支持度为 u，适配路为 v。')
para('融合支持度  S = (1 − w) × u + w × v',14,B,True,3,5,25,1)
para('w 表示适配分支的权重。分数只用于对应区间内比较。预测文件的 prob 字段保存对数支持度，不能跨区间重新排序，也不能直接当作正确概率。')
h('4.2　保护集合，允许段内调整')
table([3.6,3,9.4],[['原候选范围','适配权重','排序与补位规则'],['第 1–3 名','0.50','仅在原前三名内重排，已有成员不会被替换。'],['第 4–5 名','0.50','仅在此段内重排，保留原前五名成员。'],['剩余候选','0.10','从两路并集中排除已选项，依次补至最多 10 项。']],num=(1,),em=(1,))
h('4.3　两个实际补位案例')
para('逐条检查发现，下面两条记录的主分支都只返回两组不同的反应物。适配分支提供了缺少的第三组，恰好与对应真值匹配。两条记录解释了全部 Top-3 净增。')
table([3.4,4.2,4.2,4.2],[['测试行号','主分支候选数','原正确名次','融合后正确名次'],['3588','2','未命中','第 3 名'],['4150','2','未命中','第 3 名']],num=(1,2,3))
note('行号从 0 开始。若原本已有三组候选，段内重排只改变名次，不改变 Top-3 命中状态。')
src('scripts/fusion_rank.py；reports/fusion_test.csv；predictions/fusion_evidence.zip 中的主分支预测。')
page('5　从单视图实验到融合权重选择')
lead('主模型和适配器在训练集更新参数。在 5001 条验证样本中，我们沿用固定抽取的 1000 条开发样本比较方案，用其余 4001 条确认选择。测试真值不参与这两步。')
h('5.1　先验证单模块是否够用')
table([7.8,2.7,2.7,2.8],[['开发集方案（1000 条）','Top-1','Top-3','Top-10'],['官方权重，单视图','—','868','—'],['微调权重，单视图','638','873','946'],['微调后按分差追加随机视图','—','843','—'],['标准视图直接启用适配器','639','870','946'],['适配器仅在原前三名中调整首选','639','873','946'],['双视图分段融合','656','873','952']],num=(1,2,3),em=(6,),size=9.8)
note('各列为命中数。横线表示该轮对照只引用已有 Top-3 记录。所有行使用相同的开发样本，不能将重复试验当成独立验证。')
h('5.2　为何需要第二种视图')
para('按置信差追加随机视图的实验在 715 条样本上触发，Top-3 比微调模型少 30 条。标准视图直接启用适配器新增 8 条、丢失 11 条。限制其只调整前三名后，Top-1 新增 13 条、丢失 12 条，效果有限。')
para('我们因此改用确定性的远端起点，同时保留主分支结果。开发集上，分段融合比单路微调模型多命中 18 条首选和 6 条前十名，前三名保持 873 条。')
h('5.3　选择权重并设置回退条件')
para('前两段共用权重，从 0、0.20、0.35、0.50、0.65 中选择。剩余候选权重取 0、0.10、0.25、0.50，共 20 组组合。依次比较 Top-1、Top-10 和平均倒数排名，选出 0.50 与 0.10。若确认集的首选或前十名未改善，对应区间的适配权重归零。')
src('reports/validation_choice.json、adapter_validation.json、fusion_lock.json 中的 development 和 dev_choice。')
page('6　确认集消融与最终决策')
lead('在其余 4001 条验证样本上，最终方案比主模型多命中 46 条首选、25 条前十名，Top-3 保持 3443 条。两个区间都满足预设条件，沿用开发集选出的权重。')
h('6.1　相同样本下逐项比较')
names=['主模型，标准视图','仅改变读取起点','改变起点并启用适配器','双路分段融合，关闭适配器','双路统一权重，不分段','最终双路分段融合']
keys=['baseline','alternate_only','alternate_adapter','fusion_without_adapter','unprotected','final']
rows=[['方案','Top-1','Top-3','Top-5','Top-10','MRR@10']]
for name,key in zip(names,keys):
    v=L['confirm'][key]
    rows.append([name]+[v[k] for k in ('1','3','5','10')]+[format(v['mrr10'],'.5f')])
table([6.1,1.8,1.8,1.8,2,2.5],rows,num=(1,2,3,4,5),em=(6,),size=9.1,spacing=16,pad=100)
note('Top-K 列为命中数。MRR@10 取前十名内首个正确名次的倒数后求均值，未命中计 0。确认样本曾用于主模型整体训练监测，不能视为外部测试集。')
h('6.2　每项改动贡献了什么')
para('**视图互补。** 单独改变读取起点使 Top-3 减少 40 条。保留主路并引入第二路，在关闭适配器时仍可使 Top-1 增加 50 条、Top-10 增加 21 条，说明两个视图有互补价值。')
para('**适配器。** 在相同分段融合规则下启用适配器，Top-10 增加 4 条，Top-1 减少 4 条，Top-3 和 Top-5 持平。它对长列表有小幅贡献，不能将全部提升归因于这个模块。')
h('6.3　为何放弃更高的验证集 Top-3')
para('统一权重方案命中 3472 条，比最终方案多 29 条，但允许替换原前三名成员，也改变了尾部权重。因此 29 条差距不能单独归因于保护规则。项目优先保留已有命中，选择分段方案，随后冻结两套权重、融合系数及推理代码。')
src('reports/fusion_validation.csv、fusion_lock.json；scripts/fusion_select.py。')
page('7　完整独立推理与逐样本核查')
lead('在同一测试表上重新运行主分支，其 5007 条首个正确名次均与上次一致。融合后，有 483 条样本的首选改变，3632 条样本的候选列表出现了新成员。')
rows=[['指标','主分支','最终模型','准确率','新增','丢失','净变化']]
for k in ('1','3','5','10'):
    v=M['metrics']['fusion'][k];diff=M['vs_previous'][k]
    rows.append(['Top-'+k,M['metrics']['fresh_base'][k],v,f'{v/5007:.2%}',diff['gained'],diff['lost'],f"+{diff['net']}"])
table([2.3,2.4,2.7,2.7,1.8,1.8,2.3],rows,num=(1,2,3,4,5,6),em=(2,),size=10,pad=100)
pic('paired_gains','图 3　相对主分支的命中变化。左右共用同一计数尺度，右列给出净变化。',15.2)
h('7.1　首选与候选覆盖的变化')
para('Top-1 新增 181 条，同时丢失 156 条，净增 25 条。Top-3 与 Top-5 都没有丢失已有命中。Top-10 新增 43 条、丢失 10 条，净增 33 条。平均倒数排名 MRR@10 由 0.77285 提高至 0.77754。')
h('7.2　提升有多可靠')
para('按每条样本的命中变化做双侧配对精确检验，Top-1、Top-3、Top-5 的 p 值依次约为 0.191、0.500、0.250，Top-10 约为 0.00000555。本次最清楚的改善是长列表覆盖率。Top-3 满足不退步的目标，但仅新增两条，尚不足以证明稳定的总体提升。')
note('这些比较来自同一数据集上的多轮开发，检验结果用于描述本轮差异。尚未做多随机种子重复实验或外部测试。')
src('reports/fusion_metrics.json、fusion_test.csv；scripts/fusion_score.py。')
page('8　交付范围、证据与复核方法')
lead('最终交付由微调权重、分词器、原子适配器和冻结的融合配置共同组成。只加载主模型权重会得到单分支版本，无法复现本报告的最终排序。')
h('8.1　数据完整性与评测边界')
para('5007 条测试记录的索引、产物和反应类别全部对齐。Windows 评分使用 RDKit.js 2026.09.2，完整反应物匹配保留电荷和立体化学，片段顺序不影响结果。按输出位置与去重后计分的 Top-3 均为 4367。')
para('去映射并规范化后，有 50 条测试反应也出现在训练集，7 条也出现在验证集。剔除这 57 条的诊断结果为 4310 / 4950（87.07%）。正式评分保留全部样本。上游权重在已提供划分以外是否接触过相关反应，尚无法完全核实。')
h('8.2　最小复核清单')
table([3.5,12.5],[['用途','项目内文件'],['主模型与分词器','models/our_model/our_class_known.pth\nmodels/our_model/our_tokenizer.pkl'],['适配器与配置','models/atom_adapter/adapter.pt\nreports/fusion_lock.json'],['预测与核查','predictions/fusion/0-5007.json\npredictions/fusion_evidence.zip'],['评测与逐条名次','reports/fusion_metrics.json\nreports/fusion_test.csv'],['推理与使用说明','scripts/predict_fusion.py\nreports/fusion_experiment.md']],size=9.5,spacing=14,pad=70)
h('8.3　复核顺序与使用条件')
para('在 WSL2 的 RTX 4070 Ti 上，使用 Python 3.11、PyTorch 2.1.2 + cu121 和 RDKit 2023.09.6。先核对冻结清单中的 SHA-256，再复核两路预测与融合顺序，最后在 Windows 运行 fusion_score.py 对照真值。新产物预测只需 product 与 class 两列。')
para('项目确定双视图分段融合为最终交付版本。若需复核历史成绩，仍须补齐原始测试划分、真值、逐条预测和评分实现。这些材料的缺失不改变当前固定测试表上的实测结果。')
src('reports/split_overlap.json、gpu_reproduction.md、data_manifest.md。上游 UAlign 代码版本 536f7a605590，许可记录见上游 LICENSE。')
save()
