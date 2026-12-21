// Adds the right-click menu item and opens the side panel.

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({
    id: "check-ai",
    title: "Check selected text for AI writing",
    contexts: ["selection"],
  });
});

// Clicking the toolbar icon opens the side panel.
chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch(() => {});

chrome.contextMenus.onClicked.addListener((info, tab) => {
  if (info.menuItemId !== "check-ai" || !tab) return;

  // Must be called right away, while the click still counts as a user action.
  chrome.sidePanel.open({ windowId: tab.windowId }).catch(() => {});

  // selectionText loses line breaks, so read the selection from the page when allowed.
  const send = (text) => chrome.storage.session.set({ pending: { text, at: Date.now() } });
  chrome.scripting
    .executeScript({
      target: { tabId: tab.id, frameIds: [info.frameId ?? 0] },
      func: () => String(window.getSelection() || ""),
    })
    .then(([res]) => send(res?.result?.trim() ? res.result : info.selectionText))
    .catch(() => send(info.selectionText));
});
