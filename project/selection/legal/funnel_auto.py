"""Keyword pre-screen for the LexRubric consultation subset (layers 2-5). Output: work/screen.json"""
import json, os, re, sys
OUT = sys.argv[2] if len(sys.argv) > 2 else 'runs/legal/selection'; os.makedirs(OUT, exist_ok=True)
d=json.load(open(sys.argv[1],encoding='utf-8'))
TOP={
 '劳动':['劳动','工资','加班','辞退','开除','社保','工伤','用人单位','员工','试用期','经济补偿','劳务','裁员','年假','产假','竞业'],
 '债权债务':['借款','借贷','借钱','欠款','欠条','借条','债务','债权','还款','还钱','利息','保证人','担保','抵押','追债'],
 '房产':['房屋','租赁','租房','房东','房租','押金','购房','买房','卖房','物业','业主','拆迁','宅基地','不动产','房产','商品房','开发商'],
 '婚姻家庭继承':['离婚','婚前','婚后','夫妻','配偶','抚养','继承','遗产','遗嘱','彩礼','赡养','监护','结婚','子女'],
 '消费':['消费者','商家','退款','退货','网购','预付','充值','会员卡','三倍','十倍','七天无理由','售后','健身卡','培训机构'],
 '侵权':['侵权','人身损害','交通事故','撞','受伤','医疗事故','名誉','肖像','隐私','宠物','狗','高空抛物','损害赔偿','精神损害'],
}
FLAGS={
 'criminal':r'刑法|刑事|犯罪|罪名|[^得]罪[，。？、]|构成.{0,6}罪|公安机关|检察|量刑|判处|辩护|自首|拘役|有期徒刑',
 'crossborder':r'境外|外国|国际|跨境|香港|澳门|台湾|新加坡|马来西亚|美国|日本|罗马规约|涉外|出境',
 'corporate':r'IPO|尽职调查|合规|上市|股权|融资|破产|重整|公司法|董事|股东|审计|反垄断|数据出境|信用证',
 'local':r'北京市|上海市|广东省|深圳市|广州市|杭州市|各地|地方性|本市|当地政策|北京|上海|广州|深圳',
 'docs_heavy':r'判决书|裁定书|上传|附件|阅读我|案号|（20\d\d）|\(20\d\d\)|卷宗',
 'drafting':r'起草|草拟|拟写|帮我写|撰写|修改.{0,6}条款|审查.{0,4}合同',
 'academic':r'学术|理论|法理|学说|论文|文章作为|请附上.{0,10}原文|司法考试|下列说法|选项',
 'outdated':r'新冠|疫情|隔离|民法总则|(?<!劳动)(?<!劳动合)《合同法》|物权法》|婚姻法》|继承法》|担保法》',
}
out=[]
for x in d:
    q=x['question'].strip()
    hits={t:sum(q.count(k) for k in ks) for t,ks in TOP.items()}
    top=max(hits,key=hits.get) if max(hits.values())>0 else '其他'
    fl=[f for f,p in FLAGS.items() if re.search(p,q)]
    out.append({'id':x['ID'],'len':len(q),'topic_auto':top,'topic_hits':{k:v for k,v in hits.items() if v},'flags':fl,'question':q})
json.dump(out,open(OUT+'/screen.json','w',encoding='utf-8'),ensure_ascii=False,indent=0)
import collections
print('topic',collections.Counter(o['topic_auto'] for o in out))
print('flags',collections.Counter(f for o in out for f in o['flags']))
L2=[o for o in out if o['topic_auto']!='其他']; print('L2 topic in six:',len(L2))
L34=[o for o in L2 if not set(o['flags'])&{'criminal','crossborder','corporate','local','docs_heavy','academic','outdated'}]; print('L3-4 no excluded flags:',len(L34))
for cap in (300,400,500,600,800):
    print('len<=',cap, sum(30<=o['len']<=cap for o in L34))
