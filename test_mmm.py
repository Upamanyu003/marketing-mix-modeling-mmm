import unittest

import numpy as np

from mmm import CHANNELS, Settings, SpendScenario, adstock, fit_model, load_workbook, predict


class MarketingMixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = load_workbook("MMM_data.xlsx")
        cls.start = 1000
        cls.period = cls.frame.iloc[:1100]
        cls.model = fit_model(cls.period.iloc[:cls.start], Settings(1, 0.8, 0.5, 2), media=True)

    def test_grouped_spend_matches_workbook(self):
        np.testing.assert_allclose(
            self.frame["TV + Newspaper"], self.frame["tv"] + self.frame["newspaper"]
        )

    def test_holdout_changes_cannot_alter_fitted_transforms_or_prior_predictions(self):
        future = self.period.copy()
        future.loc[future.index[self.start + 1:], [*CHANNELS, "sales"]] *= 50
        history = future.iloc[:self.start]
        self.assertTrue((self.model.media_scale == adstock(
            history[list(CHANNELS)].to_numpy(), self.model.settings.decay
        ).max(axis=0)).all())
        np.testing.assert_allclose(
            predict(self.period, self.model, self.start)[0],
            predict(future, self.model, self.start)[0],
        )
        changed_sales = self.period.copy()
        changed_sales.loc[changed_sales.index[self.start:], "sales"] = 0
        np.testing.assert_allclose(
            predict(self.period, self.model, self.start),
            predict(changed_sales, self.model, self.start),
        )

    def test_scenario_matches_predictions_with_training_scale_and_carryover(self):
        scenario = SpendScenario(self.period, self.model, self.start)
        spend = self.period[list(CHANNELS)].to_numpy().copy()
        for factors in (np.array([0.8, 1.2, 0.0, 1.01]), np.zeros(len(CHANNELS))):
            altered = spend.copy()
            altered[self.start:] *= factors
            expected = predict(self.period, self.model, self.start, spend=altered)
            self.assertAlmostEqual(
                (expected - scenario.baseline).sum(), scenario.channel_deltas(factors).sum(), places=6
            )
        zero_radio = spend.copy()
        radio_index = CHANNELS.index("Radio")
        zero_radio[self.start:, radio_index] = 0
        impact = (scenario.baseline - predict(
            self.period, self.model, self.start, spend=zero_radio
        )).sum()
        actual = scenario.return_table().loc["Radio"]
        self.assertAlmostEqual(actual["Model-implied ROAS (zero spend)"], impact / actual["Historical spend"])

    def test_optimizer_keeps_spend_fixed_and_recomputes_revenue(self):
        scenario = SpendScenario(self.period, self.model, self.start)
        allocation, status = scenario.optimize()
        self.assertEqual(status, "Feasible scenario")
        self.assertAlmostEqual(allocation["Historical spend"].sum(), allocation["Scenario spend"].sum(), places=4)
        self.assertTrue((allocation["Spend change (%)"].abs() <= 20 + 1e-6).all())
        self.assertGreaterEqual(allocation["Model-implied revenue change"].sum(), 0)
        factors = (allocation["Scenario spend"] / allocation["Historical spend"]).to_numpy()
        spend = self.period[list(CHANNELS)].to_numpy().copy()
        spend[self.start:] *= factors
        expected = predict(self.period, self.model, self.start, spend=spend)
        self.assertAlmostEqual(
            allocation["Model-implied revenue change"].sum(), (expected - scenario.baseline).sum(), places=6
        )


if __name__ == "__main__":
    unittest.main()
