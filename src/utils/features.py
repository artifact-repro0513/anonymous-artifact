# 原始特征
BASE_FEATURE_COLUMNS = [
    "patientGender",
    "patientAge",
    "glasgowScale",
    "hematocrit",
    "hemoglobin",
    "leucocitos",
    "lymphocytes",
    "urea",
    "creatinine",
    "platelets",
    "diuresis",
    "SBP",
    "DBP",
    "glasgowScale_missing",
]

# 标签列
LABEL_COLUMN = "outcomeType"

# hash 特征维度
HASH_DIM = 64

# hash 特征名
HASH_FEATURE_COLUMNS = [f"hash_{i}" for i in range(HASH_DIM)]

# surrogate 实际使用的输入
FEATURE_COLUMNS = BASE_FEATURE_COLUMNS + HASH_FEATURE_COLUMNS