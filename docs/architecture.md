# Architecture

See Phase 1 original cells 6–7 and configs/model.json. The training context is 640 tokens; the model allocates eight extra RoPE positions. The extracted model and tokenizer are Phase 1 definitions; downstream backbone helpers include task-specific attention modes and context handling. Do not interchange them without checking behavior.
