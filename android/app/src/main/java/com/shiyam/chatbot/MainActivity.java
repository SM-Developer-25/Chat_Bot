package com.shiyam.chatbot;

import android.os.Bundle;
import android.webkit.CookieManager;
import androidx.activity.EdgeToEdge;
import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        registerPlugin(DocumentSavePlugin.class);
        EdgeToEdge.enable(this);
        // Accept cookies set by the remote API origin (https://chat-bot-ivory-alpha.vercel.app)
        // so the auth session cookie is stored and sent from the WebView's https://localhost origin.
        CookieManager cookieManager = CookieManager.getInstance();
        cookieManager.setAcceptCookie(true);
        if (getBridge() != null && getBridge().getWebView() != null) {
            cookieManager.setAcceptThirdPartyCookies(getBridge().getWebView(), true);
        }
    }
}
