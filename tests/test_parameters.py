import unittest

from shotplot.parameters import (
    ColorRangeListParameter,
    IntMapParameter,
    Parameter,
    ParameterSet,
    PointParameter,
)


class ParameterTests(unittest.TestCase):
    def test_float_clamps(self):
        p = Parameter("k", "K", 1.0, min=0, max=2)
        p.set(5)
        self.assertEqual(p.value, 2.0)
        p.set(-3)
        self.assertEqual(p.value, 0.0)

    def test_int_kind_casts(self):
        p = Parameter("k", "K", 1, kind="int")
        p.set(3.7)
        self.assertEqual(p.value, 3)
        self.assertIsInstance(p.value, int)

    def test_choice_rejects_unknown(self):
        p = Parameter("k", "K", "a", kind="choice", choices=["a", "b"])
        with self.assertRaises(ValueError):
            p.set("x")
        p.set("b")
        self.assertEqual(p.value, "b")

    def test_str_and_bool_kinds(self):
        s = Parameter("s", "S", "a", kind="str")
        s.set(5)
        self.assertEqual(s.value, "5")
        b = Parameter("b", "B", False, kind="bool")
        b.set(1)
        self.assertIs(b.value, True)

    def test_none_rejected_unless_allowed(self):
        p = Parameter("k", "K", 1.0)
        with self.assertRaises(ValueError):
            p.set(None)
        q = Parameter("k", "K", 1.0, allow_none=True)
        q.set(None)
        self.assertIsNone(q.value)
        r = PointParameter("p", "P", (0, 0), allow_none=True)
        r.set(None)
        self.assertIsNone(r.value)

    def test_notifies_only_on_change(self):
        p = Parameter("k", "K", 1.0)
        calls = []
        p.subscribe(calls.append)
        p.set(2)
        p.set(2)
        self.assertEqual(calls, [p])

    def test_unsubscribe(self):
        p = Parameter("k", "K", 1.0)
        calls = []
        p.subscribe(calls.append)
        p.unsubscribe(calls.append)
        p.set(3)
        self.assertEqual(calls, [])

    def test_reset(self):
        p = Parameter("k", "K", 1.0)
        calls = []
        p.set(4)
        p.subscribe(calls.append)
        p.reset()
        self.assertEqual(p.value, 1.0)
        self.assertEqual(len(calls), 1)

    def test_point_parameter(self):
        p = PointParameter("p", "P", (1, 2))
        self.assertEqual(p.value, (1.0, 2.0))
        p.from_json([3, 4])
        self.assertEqual(p.value, (3.0, 4.0))
        self.assertEqual(p.to_json(), [3.0, 4.0])
        with self.assertRaises(ValueError):
            p.set([1, 2, 3])

    def test_color_range_clamps(self):
        p = ColorRangeListParameter("c", "C", [((0, 0, 0), (1, 1, 1))])
        p.set([((200, -5, 60), (135, 300, 255))])
        self.assertEqual(p.value, [((179, 0, 60), (135, 255, 255))])
        self.assertEqual(p.to_json(), [[[179, 0, 60], [135, 255, 255]]])

    def test_int_map_json_roundtrip(self):
        p = IntMapParameter("m", "M", {1: 1})
        p.from_json({"3": 2})
        self.assertEqual(p.value, {3: 2})
        self.assertEqual(p.to_json(), {"3": 2})

    def test_int_map_mutate_then_set_notifies(self):
        p = IntMapParameter("m", "M", {1: 1})
        seen = []
        p.subscribe(lambda q: seen.append(dict(q.value)))
        d = p.value
        d[3] = 2
        self.assertEqual(p.value, {1: 1})  # returned object does not alias
        p.set(d)
        self.assertEqual(p.value, {1: 1, 3: 2})
        self.assertEqual(seen, [{1: 1, 3: 2}])
        self.assertEqual(p.to_json(), {"1": 1, "3": 2})

    def test_color_range_mutate_then_set_notifies(self):
        p = ColorRangeListParameter("c", "C", [((0, 0, 0), (1, 1, 1))])
        seen = []
        p.subscribe(lambda q: seen.append(q.value))
        v = p.value
        try:
            v.append(((2, 2, 2), (3, 3, 3)))
        except AttributeError:
            v = list(v) + [((2, 2, 2), (3, 3, 3))]
        self.assertEqual(len(p.value), 1)  # returned object does not alias
        p.set(v)
        self.assertEqual(len(p.value), 2)
        self.assertEqual(len(seen), 1)
        self.assertEqual(p.to_json(), [[[0, 0, 0], [1, 1, 1]], [[2, 2, 2], [3, 3, 3]]])

    def test_int_map_rejects_negative(self):
        p = IntMapParameter("m", "M", {1: 1})
        with self.assertRaises(ValueError):
            p.set({1: -1})


class ParameterSetTests(unittest.TestCase):
    def setUp(self):
        self.a = Parameter("a", "A", 1.0)
        self.b = Parameter("b", "B", 2, kind="int")
        self.ps = ParameterSet("s", [self.a, self.b])

    def test_access(self):
        self.assertIs(self.ps["a"], self.a)
        self.assertEqual(list(self.ps), [self.a, self.b])
        self.assertEqual(self.ps.value("b"), 2)
        self.assertEqual(self.ps.values(), {"a": 1.0, "b": 2})
        self.ps.update(a=5, b=7)
        self.assertEqual(self.ps.values(), {"a": 5.0, "b": 7})

    def test_set_from_json_unknown_key(self):
        with self.assertRaises(KeyError) as cm:
            self.ps.from_json({"nope": 1})
        self.assertIn("nope", str(cm.exception))
        self.assertIn("s", str(cm.exception))

    def test_json_roundtrip(self):
        self.ps.update(a=9)
        d = self.ps.to_json()
        self.ps.from_json({"a": 1.0, "b": 2})
        self.ps.from_json(d)
        self.assertEqual(self.ps.value("a"), 9.0)

    def test_subscribe_all(self):
        calls = []
        self.ps.subscribe_all(calls.append)
        self.a.set(3)
        self.b.set(4)
        self.assertEqual(calls, [self.a, self.b])


if __name__ == "__main__":
    unittest.main()
