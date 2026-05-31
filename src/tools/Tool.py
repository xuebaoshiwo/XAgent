import json
class Tool:
    def __init__(self):
        self.name = None
        self.description = None
        self.input_schema = None

    def run(self, *args, **kwargs):
        raise NotImplementedError("Tool run method not implemented")
