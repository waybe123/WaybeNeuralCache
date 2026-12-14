from waybe_neuralcache import NeuralCache

cache = NeuralCache(user="alice")
request = {"model": "demo", "version": "1", "prompt": "Hello"}
for _ in range(2):
    assert cache.get_or_compute(request, lambda r: "Hi") == "Hi"
assert cache.stats()["avoided"] == 1
print(cache.stats())
cache.close()
