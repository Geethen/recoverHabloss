// The labeller's Google Sheet (labeller/apps_script/Code.gs): the deployment's /exec URL and its SUBMIT_TOKEN.
// Neither is a secret -- every browser that opens the app downloads this file -- and the token is anti-spam, not
// authentication (CLAUDE.md). `hosts`: only the published site sends labels here; a dev server or a test server
// does not (tests/test_labeller_sheet.py serves its own config pointing at a fake sheet).
// Rotate the token here and in the deployed script's SUBMIT_TOKEN together.
window.LABELLER_CONFIG = {
  sheetUrl: "https://script.google.com/macros/s/AKfycbzVPM_hPfKqaRXPsitQpu3NRcTsd2AMuYPxCMMtCcAQIyzXjunFB_OwILgSCL2pyAuQnQ/exec",
  submitToken: "9ea9be9078082c7fba8ebfea3e1c2c4a",
  hosts: ["geethen.github.io"],
};
