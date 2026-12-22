// Reproducible scientific diagrams for the three CARE-50K reports.
const fs=require("fs"),sharp=require("sharp"),dir="reports/word/figures/";
const navy="#123D70",blue="#18589C",teal="#006E70",slate="#48617C",ice="#EDF4FC",mint="#E1F5F0",white="#FFFFFF",gold="#AA5318";
let s="";
function rect(x,y,w,h,fill,stroke=fill,r=10){
 s+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+r+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="2"/>'}
function txt(x,y,t,n=26,c=navy,b=0,a="middle"){
 s+='<text x="'+x+'" y="'+y+'" font-size="'+n+'" font-weight="'+(b?700:400)+'" fill="'+c+'" text-anchor="'+a+'">'+t+'</text>'}
function path(d,c=slate,w=3){s+='<path d="'+d+'" stroke="'+c+'" stroke-width="'+w+'" fill="none" stroke-linejoin="round"/>'}
function down(x,y,Y,c=slate){path('M'+x+' '+y+'V'+(Y-6),c);s+='<path d="M'+(x-8)+' '+(Y-12)+'l8 13 8 -13Z" fill="'+c+'"/>'}
function right(x,y,X,c=slate){path('M'+x+' '+y+'H'+(X-6),c);s+='<path d="M'+(X-12)+' '+(y-8)+'l13 8 -13 8Z" fill="'+c+'"/>'}
function box(x,y,w,h,title,sub,alt=false){
 const c=alt?teal:blue;rect(x,y,w,h,alt?mint:ice,alt?'#8AC9BF':'#B6CFE7');
 txt(x+w/2,y+h/2+(sub?-6:9),title,27,c,1);if(sub)txt(x+w/2,y+h/2+29,sub,23,slate)}
async function save(name,h){
 const svg='<svg xmlns="http://www.w3.org/2000/svg" width="2400" height="'+(2*h)+'" viewBox="0 0 1200 '+h+'"><rect width="1200" height="'+h+'" fill="white"/><g font-family="Microsoft YaHei, SimHei, sans-serif">'+s+'</g></svg>';s="";
 fs.writeFileSync(dir+name+'.svg',svg);await sharp(Buffer.from(svg)).png().toFile(dir+name+'.png')}
function molecule(x,y,i,c){
 const pts=[[0,0],[29,-17],[58,0],[58,34],[29,51],[0,34],[-31,-18], [90,51]]
 for(let j=0;j<8;j++){const [u,v]=pts[j],[a,b]=pts[j<6?(j+1)%6:j===6?0:3];path('M'+(x+u)+' '+(y+v)+'L'+(x+a)+' '+(y+b),c,4)}
 pts.forEach(([u,v],j)=>s+='<circle cx="'+(x+u)+'" cy="'+(y+v)+'" r="'+(j===i?12:6)+'" fill="'+(j===i?gold:c)+'"/>')}
async function draw(){
 rect(210,8,780,70,navy);txt(600,54,'目标产物 SMILES ＋ 已知反应类别',30,white,1)
 path('M600 78 V103 H290 M600 103 H910');down(290,103,133);down(910,103,133)
 for(const i of [0,1]){
 const x=10+i*620,c=i?teal:blue,center=x+280
 rect(x,135,560,126,i?mint:ice)
 molecule(x+63,180,i?7:6,c)
 txt(x+345,187,i?'适配分支   远端起点':'主分支   规范起点',28,c,1)
 txt(x+346,229,i?'按图距离选择另一端原子':'使用规范化的原子顺序',23,slate)
 down(center,262,294,c)
 box(x,295,560,98,'图注意力编码器','共享微调模型的图编码权重',i)
 down(center,394,428,c)
 box(x,429,560,105,i?'类别门控原子适配器':'保留原子表示',i?'局部与全局特征共同调节残差':'零残差，保持主模型输出',i)
 down(center,535,569,c)
 box(x,570,560,96,'Transformer 解码器','束宽 10，合并等价候选',i)
 down(center,667,707,c)
 }
 rect(10,708,1180,73,navy);txt(600,755,'对齐候选集合，分别归一化两路分数',29,white,1)
 for(const [i,t,st] of [[0,'第 1–3 名','段内重排，适配权重 0.50'],[1,'第 4–5 名','段内重排，适配权重 0.50'],[2,'其余候选','并集补位，适配权重 0.10']]){
 let x=10+400*i;down(x+190,782,818);box(x,820,380,110,t,st,i===2)}
 path('M200 931 V962 H1000 V931');down(600,931,995)
 rect(115,996,970,74,teal);txt(600,1044,'输出至多 10 组反应物，保留主分支前 3 和前 5 集合',28,white,1)
 await save("fusion_architecture",1080)
 box(10,9,315,88,'原子表示 h','512 维');right(326,53,405);box(405,9,390,88,'归一化与降维','512 → 32 维，得到 z')
 right(796,53,884);box(885,9,305,88,'分子均值 μ','只统计有效原子',true)
 down(600,98,153);path('M1037 97 V122 H725');down(725,122,153)
 box(405,154,390,96,'局部偏差 z − μ','线性变换后加入类别嵌入',true)
 box(10,154,315,96,'反应类别','映射为 32 维向量',true);right(326,202,405,teal)
 down(600,251,299,teal);box(405,300,390,95,'Sigmoid 门控','按通道调节 SiLU(z)',true)
 right(796,348,884,teal);box(885,300,305,95,'上投影','32 → 512 维',true)
 path('M167 97 V124 H2 V450 H400');right(400,450,438);txt(208,423,'保留输入 h',25,blue,1)
 path('M1037 396 V450 H820');path('M820 450 H766 l13 -8 M766 450 l13 8',teal)
 rect(440,413,320,75,navy);txt(600,460,'残差相加   h′ = h + Δh',26,white,1)
 await save("fusion_gate",500)
 box(8,8,345,100,'输入','产物及反应类别');right(355,58,419)
 box(421,8,357,100,'生成候选','类别条件模型');right(779,58,843)
 box(845,8,347,100,'冻结预测','保留行号与排名',true);down(1018,109,180)
 box(8,181,345,100,'评分真值','完整反应物集合');right(355,231,419)
 box(421,181,357,100,'统一规范化','保留立体化学与电荷',true);right(779,231,843)
 box(845,181,347,100,'逐行比对','同规则处理预测与真值',true)
 await save('proposal_flow',292)
 const nums=[3315,1036,411,245],labels=['首选命中','第 2–3 名命中','第 4–10 名命中','前十未命中']
 let offset=10;const colors=[blue,teal,'#CB7336','#7F90A8']
 nums.forEach((n,i)=>{let w=n*1180/5007;rect(offset,12,w,48,colors[i],white,0);offset+=w;let x=12+i*300;rect(x,100,16,16,colors[i],colors[i],2);txt(x+32,118,labels[i],26,slate,0,'start');txt(x+32,174,n+' 条',36,colors[i],1,'start')})
 await save('midterm_coverage',190)
 const r=JSON.parse(fs.readFileSync('reports/fusion_metrics.json'))
 txt(510,42,'丢失命中',26,gold,1,'end');txt(570,42,'新增命中',26,teal,1,'start');txt(1110,42,'净变化',26,navy,1)
 path('M540 60 V350','#8096AC',2)
 for(const [i,k] of [1,3,5,10].entries()){
 const v=r.vs_previous[k],y=102+70*i
 txt(12,y+9,'Top-'+k,27,navy,1,'start')
 if(v.lost)rect(540-2.04*v.lost,y-15,2.04*v.lost,30,'#CC7943','#CC7943',0)
 rect(540,y-15,v.gained*2.04,30,teal,teal,0)
 txt(519-2.04*v.lost,y+9,v.lost,25,gold,1,'end');txt(561+2.04*v.gained,y+9,v.gained,25,teal,1,'start');txt(1110,y+9,'+'+v.net,29,navy,1)}
 await save('paired_gains',365)
}
draw()
