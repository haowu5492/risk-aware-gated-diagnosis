"""有本地模型时，用 Streamlit 的测试接口重走视频演示步骤。"""

import unittest

from streamlit.testing.v1 import AppTest

from core import O, ROOT


@unittest.skipUnless((O / "summary.csv").exists(), "请先生成本地实验结果")
class DashboardTest(unittest.TestCase):
    def assert_page(self, app, *texts):
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        html = "\n".join(item.value for item in app.markdown)
        for text in texts:
            self.assertIn(text, html)

    def test_demo(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assert_page(app, "M4  局部软门控（本文）")
        self.assertEqual(app.number_input[0].value, 4815)
        app.main.radio[0].set_value("5%").run()
        self.assert_page(app, "规则权重 40.3%", 'class="result">正常')
        app.sidebar.radio[1].set_value("液压泵 · HY").run()
        self.assert_page(app, "严重泄漏")
        self.assertEqual(app.number_input[0].value, 943)
        app.sidebar.radio[0].set_value("实验分析").run()
        app.main.radio[0].set_value("5%").run()
        self.assert_page(app, "2.89%", "0.20%", "跨级漏报率")
        app.sidebar.radio[1].set_value("加工设备 · AI4I").run()
        self.assert_page(app, "故障 F1", "0.7968")
        app.sidebar.radio[0].set_value("遗传优化").run()
        self.assert_page(app, "满足平均及最高噪声约束")
        app.selectbox[1].set_value("局部软门控（无风险约束）").run()
        self.assert_page(app, "无约束对照")
