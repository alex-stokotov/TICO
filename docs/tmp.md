fake_quantization in TICO and pytorch использует разный подход к округлению результата деления на scale:
+ pytorch использует округление к четному:
	+ `scale = 2, val = 1, val quantized = val / scale = 1 / 2 = 0.5` -> pytorch округляет к четному 0
	+ `scale = 2, val = 3, val quantized = val / scale = 3 / 2 = 1.5` -> pytorch округляет к четному 2
+ circle runtime округляет к большему
	+ `scale = 2, val = 1, val quantized = val / scale = 1 / 2 = 0.5` -> circle runtime округляет к 1
	+ `scale = 2, val = 3, val quantized = val / scale = 3 / 2 = 1.5` -> circle runtime округляет к 2

Приммер на котором можно повторить:
```python
class Model(torch.nn.Module):
    def forward(self, x):
	    # input x = 0.25
	    # x quantized = (0.25 / 0.25) * 0.25 = 1 * 0.25 = 0.25
        x = torch.fake_quantize_per_tensor_affine(x, 0.25, 128, 0, 255)
        # torch:           result = (0.25 / 0.5) * 0.5 = 0 * 0.5 = 0
        # cirecle runtime: result = (0.25 / 0.5) * 0.5 = 1 * 0.5 = 0.5
        return torch.fake_quantize_per_tensor_affine(x, 0.5, 128, 0, 255)

x = torch.tensor([0.25])
model = Model().eval()

pytorch_res = model(x).item()

runtime = CircleReferenceRuntime(tico.convert(model, (x,)).circle_binary)
circle_res = runtime.run([x], mode=ExecutionMode.FAKE_QUANTIZE).outputs[0].item()

# pytorch_res=0.0, circle_res=0.5
print(f"{pytorch_res=}, {circle_res=}")
```

В этом примере мы на вход подаем 0.25 которое чз scale=0.5 округляется 
+ до 0 в pytorch fake quantize
+ до 1 в circle runtime

Такое расхождение может приводить к проблеме точности алгоритмов оптимизации квантизации если внутри алгоритма мы используем pytorch fake quantize а потом на реальном железе запускается circle runtime. Например `tico/quantization/wrapq/observers/affine_base.py` использует pytorch fake quantize в fake_quant. Например 782 ПР запускает GPTQ+PTQ послойно в LLamaGPTQQuantizer. Сначала подбираются оптимальные квантизованые веса (by GPTQ) для 1го слоя, потом запускается PTQ для подбора оптимальных scale для активаций 1го слоя, потом прогоняется 1й слой чтобы получить выходные активации 1го слоя и использовать их как входные активации 2го слоя. При таком подходе если affine_base.py обсервер используется для подбора scale для активаций 1го слоя (которая использует pytorch fake quantize), а потом на реальном железе у нас используется circle runtime способ округдления - то это может привести к неправильному подбору опьимальных параметров квантизаций GPTQ (GPTQ использует выход 1го слоя для построения матрицы Гесса и минимизации по ней ошибки).

Пример
```python
class Activation(torch.nn.Module):
    def forward(self, x):
        # All inputs are exact on the first grid. Only 0.25 is a tie on the second.
        x = torch.fake_quantize_per_tensor_affine(x, 0.25, 128, 0, 255)
        return torch.fake_quantize_per_tensor_affine(x, 0.5, 128, 0, 255)


@torch.no_grad()
def main():
    x = torch.tensor([[0.25, 0.5], [0.5, 0.0]])
    activation = Activation().eval()
    runtime = CircleReferenceRuntime(tico.convert(activation, (x,)).circle_binary)
    result = runtime.run((x.numpy(),), mode=ExecutionMode.FAKE_QUANTIZE)
    circle = torch.from_numpy(result.outputs[0])

    weight = torch.tensor([[3.75, 15.0]])
    target = circle @ weight.T
    mse = {}
    # For example explained above, here we assume that calibration is from previous layer
    for source, calibration in (("PyTorch", activation(x)), ("Circle", circle)):
        layer = torch.nn.Linear(2, 1, bias=False)
        layer.weight.copy_(weight)
        config = GPTQConfig(
            weight_bits=4, mse="mse_for_gptq", actorder=False, show_progress=False
        )
        gptq = GPTQQuantizer(config)
        gptq.prepare(layer)
        layer(calibration)
        gptq.convert(layer)

        mse[source] = (layer(circle) - target).square().mean().item()
        scale = layer.quantizers[""].scale.item()
        # Calibration=PyTorch, MSE on Circle inputs=0.01562500
        # Calibration=Circle,  MSE on Circle inputs=0.00572499
        print(
            f"Calibration={source}, scale={scale:.2f}, MSE on Circle inputs={mse[source]:.8f}"
        )
```
