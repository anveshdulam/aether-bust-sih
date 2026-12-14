import { test, expect } from '@playwright/test';

test.describe('AETHER-BUST Operational Console Smoke Test', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/');
  });

  test('UX-2: Workstation panels, map domain, and XAI rails render cleanly', async ({ page }) => {
    await expect(page.getByText('AETHER-BUST')).toBeVisible();
    await expect(page.getByText('INDIA 0.25°', { exact: true })).toBeVisible();
    await expect(page.locator('#forecast-run-select')).toBeVisible();
    await expect(page.getByText('Target Variable')).toBeVisible();
    await expect(page.getByText('Map Field Layer')).toBeVisible();
    await expect(page.getByText('Raster Opacity')).toBeVisible();
    await expect(page.getByText('Telemetry')).toBeVisible();
    await expect(page.getByText('Explainability (XAI)')).toBeVisible();
  });

  test('UX-3: Scrubber pills & slider update forecast lead horizon', async ({ page }) => {
    const scrubber = page.locator('#lead-time-scrubber');
    await expect(scrubber).toBeVisible();
    await page.getByRole('button', { name: 'D5' }).click();
    await expect(page.getByText('DAY 5', { exact: true })).toBeVisible();
    await expect(page.getByText('+120h UTC')).toBeVisible();
  });

  test('UX-4: Layer switching, Daylight theme toggle, and Analyst drawer work', async ({ page }) => {
    await page.getByRole('button', { name: /Bust Probability/i }).click();
    await expect(page.getByText('Layer: p_bust')).toBeVisible();

    await page.getByRole('button', { name: 'Toggle color theme' }).click();
    await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');
    await page.getByRole('button', { name: 'Toggle color theme' }).click();
    await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');

    await page.getByRole('button', { name: 'Open AETHER Support' }).click();
    await expect(page.locator('#aether-chat-input')).toBeVisible();
  });
});
