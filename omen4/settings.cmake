# Change the second value or override it with -DNAME=value before -P.
function(omen_default name value)
    if(NOT DEFINED ${name})
        set(${name} "${value}" PARENT_SCOPE)
    endif()
endfunction()

omen_default(OPTIMIZE       ON)
omen_default(QSA_DECODE     ON)
omen_default(QSA_BATCH      ON)
omen_default(POOL_FAST      ON)
omen_default(PASCAL_ROWS    ON)
omen_default(KV_TYPE        q4_0)
omen_default(INDEX_TYPE     same)
# 0 uses the original QSA pools. For 64 or 128, TOP_BLOCKS=0 keeps the model token budget.
omen_default(BLOCK_SIZE     0)
omen_default(TOP_BLOCKS     0)
# Hot K/V rows per GPU QSA layer. Zero keeps the normal cache placement.
omen_default(KV_HOT_ROWS    0)
omen_default(KV_HOT_SPLIT   ON)
omen_default(KV_HOT_PACK    OFF)
# Log every N microbatches. Zero disables runtime samples.
omen_default(QSA_LOG_EVERY  32)
omen_default(COMPACT_ROWS   ON)
omen_default(MOE_LORA_SPLIT ON)
omen_default(BATCH          128)
omen_default(UBATCH         32)
omen_default(CPU_MOE_LAYERS 40)
omen_default(MOE_CACHE_MIB  0)
omen_default(MOE_CPU_SHARE  0)
# Speculative decoding applies only to the generated server command.
omen_default(SPEC_TYPE      none)
omen_default(DRAFT_TOKENS   3)
