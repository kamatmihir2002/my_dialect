import torch

#######################################
# base case
a = torch.rand((100), dtype = torch.float32)
a_special_entr = torch.special.entr(a)

#######################################
# accepts integer inputs, gives outputs
a = torch.randint(low = 0, high = 100, size = (100,), dtype = torch.int8)
b = torch.special.entr(a)
print(b)

a = torch.randint(low = 0, high = 100, size = (100,), dtype = torch.int16)
b = torch.special.entr(a)
print(b)

#######################################
# accepts inputs and gives outputs for different float widths.
a = torch.randint(low = 0, high = 100, size = (100,), dtype = torch.int8)
out = torch.zeros((100,), dtype = torch.float16)
b = torch.special.entr(a, out = out)
print(out)

#######################################
# -inf on negative numbers
a = torch.tensor([-2.5])
b = torch.special.entr(a)
print(b)

#######################################
# 0 on zero input
a = torch.tensor([+0.0])
b = torch.special.entr(a)
print(b)

a = torch.tensor([-0.0])
b = torch.special.entr(a)
print(b)

#######################################
# Runtime error on int outputs.
out = torch.zeros((100,), dtype = torch.int32)
a = torch.randint(low = 1, high = 100, size = (100,), dtype = torch.int32)
try:
    b = torch.special.entr(a, out=out)
    print(b)
except RuntimeError as e:
    print(e)
