def warmup_decay_schedule(base_lr: float, warmup_steps: int, total_steps: int, current_step: int) -> float:
    """
    Returns the learning rate for the requested training step.
    """
    
    if current_step < warmup_steps and current_step < total_steps:
        lr = base_lr * (current_step)/(warmup_steps)
        

    elif current_step >= warmup_steps and current_step < total_steps:
        lr = base_lr * (total_steps - current_step)/(total_steps - warmup_steps)

    else:
        return 0

    return lr


    
    pass