"""_fix_in_shape_unpack: pad a 3-name unpack of in_shape, and leave correct code unchanged."""
import ast
import unittest

try:
    from ab.gpt.util.nn.PostprocessNN import _fix_in_shape_unpack
except ImportError as exc:
    from _unittest_bridge import skip_module
    skip_module(f"needs ab.gpt: {exc}")


def body(line: str) -> str:
    return f"def f(in_shape):\n    {line}\n"


class InShapeUnpackTest(unittest.TestCase):
    def test_three_names_are_padded(self):
        for line in ("c, h, w = in_shape", "(c, h, w) = in_shape", "c,h,w=in_shape"):
            new, message = _fix_in_shape_unpack(body(line))
            self.assertEqual(new, body("_, c, h, w = in_shape"), line)
            self.assertIsNotNone(message)

    def test_comment_is_kept(self):
        new, _ = _fix_in_shape_unpack(body("c, h, w = in_shape  # input"))
        self.assertEqual(new, body("_, c, h, w = in_shape  # input"))

    def test_every_three_name_line_is_padded(self):
        code = body("c, h, w = in_shape") + body("a, b, d = in_shape")
        new, _ = _fix_in_shape_unpack(code)
        self.assertEqual(new, body("_, c, h, w = in_shape") + body("_, a, b, d = in_shape"))
        ast.parse(new)

    def test_correct_code_is_unchanged(self):
        for line in (
            "_, C, H, W = in_shape",
            "(_, C, H, W) = in_shape",
            "B, C, H, W = in_shape",
            "c, h, w = in_shape[1:]",
            "C = in_shape[1]",
        ):
            code = body(line)
            self.assertEqual(_fix_in_shape_unpack(code), (code, None), line)

    def test_branch_on_length_is_unchanged(self):
        code = (
            "def f(in_shape):\n"
            "    if len(in_shape) == 4:\n"
            "        _, c, h, w = in_shape\n"
            "    elif len(in_shape) == 3:\n"
            "        c, h, w = in_shape\n"
        )
        self.assertEqual(_fix_in_shape_unpack(code), (code, None))


if __name__ == "__main__":
    unittest.main()
