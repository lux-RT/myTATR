# 原测试千图中哪些表被改对了

[实验条件和完整对照](README.md) · [全部 1,000 张图三组评分](regression/metrics.csv) · [核验记录](regression/audit.json)

## 新增全对的 22 张图片

下表列出这 22 张图片实际改动的全部 33 个单元格。序号按原始名单排列，R 表示行，C 表示列，均从 1 开始。18 张图只调整了词间或符号旁的空格。第 97 张纠正了同列编号前缀，第 251 张补回小数点，第 611 张恢复了两个空白格。第 150 张同时涉及空格和重复值核对。

| 原序号 | 图片 ID | 位置 | 上一版 | 融合后 | 采用理由 |
|---:|---|---|---|---|---|
| 1 | PMC6002055_table_2 | R8C1 | 「A female-oriented romantic/eroticgenre」 | 「A female-oriented romantic/erotic genre」 | 文字间距 |
| 54 | PMC2890541_table_1 | R3C1 | 「≥140/90mmHg」 | 「≥140/90 mmHg」 | 文字间距 |
| 97 | PMC5731861_table_2 | R5C1 | 「bsa-miR-324-3p」 | 「hsa-miR-324-3p」 | 格式一致性 |
| 97 | PMC5731861_table_2 | R20C1 | 「bsa-miR-16-5p」 | 「hsa-miR-16-5p」 | 格式一致性 |
| 116 | PMC4905993_table_1 | R1–2C1 | 「Clinicalisolates」 | 「Clinical isolates」 | 文字间距 |
| 150 | PMC1621074_table_1 | R1C1 | 「patientno.」 | 「patient no.」 | 文字间距 |
| 150 | PMC1621074_table_1 | R2C5 | 「n. a」 | 「n. a.」 | 同行同列重复值 |
| 251 | PMC4954800_table_15 | R5C2 | 「027」 | 「0.27」 | 补回小数点 |
| 296 | PMC4992376_table_2 | R1C2 | 「Number(N=2,033)」 | 「Number (N=2,033)」 | 文字间距 |
| 331 | PMC2900270_table_1 | R1C2–3 | 「DelineatingEST」 | 「Delineating EST」 | 文字间距 |
| 331 | PMC2900270_table_1 | R1–2C6 | 「CE(cM/Mb)」 | 「CE (cM/Mb)」 | 文字间距 |
| 350 | PMC5755763_table_0 | R8C4 | 「11MONTHS21 DAYS」 | 「11 MONTHS 21 DAYS」 | 文字间距 |
| 352 | PMC4409294_table_2 | R3C1 | 「Preoperative AXL (n= 10)」 | 「Preoperative AXL (n = 10)」 | 文字间距 |
| 372 | PMC5669945_table_3 | R1C1 | 「Proteins (arbitraryunits)」 | 「Proteins (arbitrary units)」 | 文字间距 |
| 372 | PMC5669945_table_3 | R2C3 | 「1.10(0.90-1.42)」 | 「1.10 (0.90-1.42)」 | 文字间距 |
| 393 | PMC6072113_table_3 | R2C1 | 「No.of miRNA-RNA interactions」 | 「No. of miRNA-RNA interactions」 | 文字间距 |
| 521 | PMC5673205_table_2 | R3C4 | 「Extracellularmatrix structural constituent」 | 「Extracellular matrix structural constituent」 | 文字间距 |
| 611 | PMC6182189_table_0 | R5C3 | （空） | 「6 (LAV, RAV, VCI, VCS, RRV, LRV)」 | 原空白格补字 |
| 611 | PMC6182189_table_0 | R5C4 | （空） | 「6 (LAV, RAV, VCI, VCS, RRV, LRV)」 | 原空白格补字 |
| 642 | PMC3500262_table_2 | R2C3 | 「Repeat number Mean± SD」 | 「Repeat number Mean ± SD」 | 文字间距 |
| 642 | PMC3500262_table_2 | R3C5 | 「16.50±8.88」 | 「16.50 ± 8.88」 | 文字间距 |
| 703 | PMC5174749_table_4 | R4C3 | 「PMCand PubMed」 | 「PMC and PubMed」 | 文字间距 |
| 703 | PMC5174749_table_4 | R5C3 | 「Wikipediaand PubMed」 | 「Wikipedia and PubMed」 | 文字间距 |
| 788 | PMC4581328_table_0 | R22C4 | 「1919±319」 | 「1919 ± 319」 | 文字间距 |
| 788 | PMC4581328_table_0 | R22C5 | 「501±77」 | 「501 ± 77」 | 文字间距 |
| 788 | PMC4581328_table_0 | R22C6 | 「118±25」 | 「118 ± 25」 | 文字间距 |
| 788 | PMC4581328_table_0 | R22C7 | 「35±14」 | 「35 ± 14」 | 文字间距 |
| 794 | PMC4747588_table_0 | R6C1 | 「MentalImage」 | 「Mental Image」 | 文字间距 |
| 867 | PMC4956277_table_0 | R1C4 | 「N°(%) of detected cases」 | 「N° (%) of detected cases」 | 文字间距 |
| 908 | PMC2701420_table_1 | R2C1 | 「TrainingDataset」 | 「Training Dataset」 | 文字间距 |
| 948 | PMC3433116_table_0 | R1C1–2 | 「ScvO2 <70%」 | 「ScvO2 < 70%」 | 文字间距 |
| 948 | PMC3433116_table_0 | R1C3–4 | 「ScvO2 >75%」 | 「ScvO2 > 75%」 | 文字间距 |
| 971 | PMC5716782_table_0 | R1C2 | 「N=202(%)」 | 「N = 202 (%)」 | 文字间距 |

## 逐格核对发现的 7 处误改

在结构与标注可逐格对应的 815 张表中，下面这些位置的旧输出与标注相同。七张表在其他位置原本已有错误，因此整表全对数量没有因这些误改而下降。尤其需要检查比较符号、脚注与单位，单纯依赖同行同列的模式可能改变含义。

| 原序号 | 图片 ID | 位置 | 上一版 | 融合后 | 采用理由 |
|---:|---|---|---|---|---|
| 82 | PMC6201149_table_0 | R4C2 | 「69.4±14.8」 | 「69.4 ± 14.8」 | 文字间距 |
| 177 | PMC3189959_table_1 | R2C6 | 「Day 2a」 | 「Day 2°」 | 格式一致性 |
| 227 | PMC5722909_table_0 | R8C1 | 「≥38」 | 「>38」 | 格式一致性 |
| 586 | PMC3126712_table_2 | R11C8 | 「NAs」 | 「NAS」 | 同行同列重复值 |
| 590 | PMC4961959_table_1 | R5C3 | （空） | 「T I」 | 原空白格补字 |
| 593 | PMC4893713_table_2 | R3C4 | 「108.29±1.94b」 | 「108.29±1.94°」 | 格式一致性 |
| 950 | PMC4614346_table_1 | R2C5 | 「ACB-AbR-1」 | 「ACB- AbR-1」 | 文字间距 |

## 两次识别都遗漏的内容

第 403 张 PMC3366879_table_1 第 3 行第 3 列的参考文字为 2.2，首轮和局部识别都输出 22。系统保留了 22。按同列数字格式直接补点可能错误改变数值量级，当前规则要求有实际识别候选。

## 核验范围

批量评估复用首轮缓存。第 1、97、251、611 张另用原图从 TATR 和整图 OCR 开始运行，再做二次识别与融合，四张输出的完整表格对象均与批量评估一致。
