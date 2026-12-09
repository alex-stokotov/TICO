```
-> GPTQQuantizer : prepare(torch.nn.Module)
note right
    model.forward = types.MethodType(model_forward_wrapper, model)
    self._first_layer_ref.forward = types.MethodType(forward, self._first_layer_ref)
    
    def forward(layer, *args, **kwargs):
        # collect inputs and stop
        raise StopForward
    
    def model_forward_wrapper(_model, *m_args, **m_kwargs):
        try:
            return self._orig_model_forward(*m_args, **m_kwargs)
        except StopForward:
            # We stopped after the first layer
            return None
end note

<- GPTQQuantizer : model with redefined forward

<-> GPTQQuantizer : model(x) -> GPTQQuantizer::model_forward_wrapper(x)

-> GPTQQuantizer : convert(torch.nn.Module)
```
