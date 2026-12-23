"""Explicit storage estimates; activation estimates are not allocator measurements."""


# Menghitung parameter dan ukuran penyimpanannya agar kebutuhan dasar model dapat
# dilihat.
def parameter_report(model):
    groups = {
        name: sum(parameter.numel() for parameter in module.parameters())
        for name, module in model.named_children()
    }
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return dict(
        total_parameters=total,
        trainable_parameters=trainable,
        components=groups,
        parameter_bytes=sum(
            parameter.numel() * parameter.element_size()
            for parameter in model.parameters()
        ),
        buffer_bytes=sum(
            buffer.numel() * buffer.element_size() for buffer in model.buffers()
        ),
    )
