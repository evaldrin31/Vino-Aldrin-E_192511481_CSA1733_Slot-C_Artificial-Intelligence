// HELIOS-AI ESP32 edge node (V3): forwards helmet/alcohol events to the backend, finds it by UDP broadcast
// Dashboard + Authority Panel + Safety Engine
// + backend auto-discovery (no more editing the laptop IP)

#include <Wire.h>
#include <RTClib.h>
#include <Preferences.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <WebServer.h>
#include <HTTPClient.h>

RTC_DS3231 rtc;
Preferences prefs;
HardwareSerial ArduinoSerial(2);
WebServer server(80);
WiFiUDP udp;

const char* ssid = "Vino's A36";
const char* password = "potatoespotate";
const int DISCOVERY_PORT = 4210;
String backendURL = "";   // filled automatically when the laptop backend announces itself

int safetyScore;
int helmetViolations;
int alcoholViolations;
String lastState = "SAFE";
String violationHistory[50];
int historyCount = 0;

String getStatus()
{
  if(safetyScore >= 90) return "Excellent";
  if(safetyScore >= 70) return "Good";
  if(safetyScore >= 50) return "Warning";
  return "High Risk";
}

String getTimeString()
{
  DateTime now = rtc.now();
  char buf[25];
  sprintf(buf,"%02d/%02d/%04d %02d:%02d:%02d",
    now.day(),now.month(),now.year(),
    now.hour(),now.minute(),now.second());
  return String(buf);
}

void saveData()
{
  prefs.putInt("score", safetyScore);
  prefs.putInt("helmet", helmetViolations);
  prefs.putInt("alcohol", alcoholViolations);
  prefs.putString("lastState", lastState);
  prefs.putInt("historyCount", historyCount);
  for(int i=0;i<historyCount;i++)
    prefs.putString(("hist"+String(i)).c_str(), violationHistory[i]);
}

void addHistory(String violation)
{
  String entry = getTimeString() + " -> " + violation;
  if(historyCount < 50)
    violationHistory[historyCount++] = entry;
  else
  {
    for(int i=0;i<49;i++)
      violationHistory[i] = violationHistory[i+1];
    violationHistory[49] = entry;
  }
  saveData();
}

// backend broadcasts "HELIOS-AI:<port>" every 2s - pick up its current IP
void checkDiscovery()
{
  int n = udp.parsePacket();
  if(!n) return;
  char buf[32];
  int len = udp.read(buf, sizeof(buf) - 1);
  if(len <= 0) return;
  buf[len] = 0;
  String msg = String(buf);
  if(!msg.startsWith("HELIOS-AI:")) return;
  String url = "http://" + udp.remoteIP().toString() + ":" + msg.substring(10) + "/api/violation";
  if(url != backendURL)
  {
    backendURL = url;
    prefs.putString("backend", backendURL);
    Serial.print("Backend found: ");
    Serial.println(backendURL);
  }
}

void sendViolationToBackend(String type, int score)
{
  if(WiFi.status() != WL_CONNECTED) return;
  if(backendURL == "")
  {
    Serial.println("Backend not found yet, skipping POST");
    return;
  }
  HTTPClient http;
  http.begin(backendURL);
  http.setTimeout(2000);
  http.addHeader("Content-Type", "application/json");
  String ts = getTimeString();
  String body = "{\"type\":\"" + type + "\",\"score\":" + String(score) + ",\"timestamp\":\"" + ts + "\"}";
  int httpCode = http.POST(body);
  Serial.print("Backend Response: ");
  Serial.println(httpCode);
  http.end();
}

String getDashboardHTML()
{
  int totalViolations = helmetViolations + alcoholViolations;
  String html = "<!DOCTYPE html><html><head><title>HELIOS-X</title></head><body>";
  html += "<h1>HELIOS-X Dashboard</h1>";
  html += "<p>Safety Score: " + String(safetyScore) + "</p>";
  html += "<p>Status: " + getStatus() + "</p>";
  html += "<p>Helmet Violations: " + String(helmetViolations) + "</p>";
  html += "<p>Alcohol Violations: " + String(alcoholViolations) + "</p>";
  html += "<p>Total Violations: " + String(totalViolations) + "</p>";
  html += "<hr><h2>Authority Panel</h2>";
  html += "<h3>Recent Violations</h3>";
  int start = max(0, historyCount - 10);
  for(int i=start;i<historyCount;i++)
    html += violationHistory[i] + "<br>";
  html += "<br><a href='/admin'>Admin Panel</a></body></html>";
  return html;
}

void handleDashboard()
{
  server.send(200, "text/html", getDashboardHTML());
}

void handleAdmin()
{
  String html = "<!DOCTYPE html><html><head><title>Authority Panel</title></head><body>";
  html += "<h1>Authority Panel</h1>";
  html += "<a href='/resetScore'>Reset Score</a><br><br>";
  html += "<a href='/resetViolations'>Reset Violations</a><br><br>";
  html += "<a href='/clearHistory'>Clear History</a><br><br>";
  html += "<a href='/dashboard'>Back Dashboard</a>";
  html += "</body></html>";
  server.send(200, "text/html", html);
}

void handleResetScore()
{
  safetyScore = 100;
  saveData();
  server.send(200, "text/html", "<!DOCTYPE html><html><body><p>Score Reset</p><a href='/dashboard'>Back</a></body></html>");
}

void handleResetViolations()
{
  helmetViolations = 0;
  alcoholViolations = 0;
  saveData();
  server.send(200, "text/html", "<!DOCTYPE html><html><body><p>Violations Reset</p><a href='/dashboard'>Back</a></body></html>");
}

void handleClearHistory()
{
  historyCount = 0;
  for(int i=0;i<50;i++) violationHistory[i] = "";
  saveData();
  server.send(200, "text/html", "<!DOCTYPE html><html><body><p>History Cleared</p><a href='/dashboard'>Back</a></body></html>");
}

void setup()
{
  Serial.begin(115200);
  ArduinoSerial.begin(9600, SERIAL_8N1, 16, 17);
  Wire.begin(21,22);
  rtc.begin();
  prefs.begin("heliosx", false);
  safetyScore = prefs.getInt("score",100);
  helmetViolations = prefs.getInt("helmet",0);
  alcoholViolations = prefs.getInt("alcohol",0);
  lastState = prefs.getString("lastState","SAFE");
  historyCount = prefs.getInt("historyCount",0);
  for(int i=0;i<historyCount;i++)
    violationHistory[i] = prefs.getString(("hist"+String(i)).c_str(),"");
  backendURL = prefs.getString("backend","");   // last known, gets replaced as soon as an announce arrives

  WiFi.mode(WIFI_STA);
  Serial.println("Connecting to WiFi...");
  Serial.print("SSID: ");
  Serial.println(ssid);
  WiFi.begin(ssid, password);
  int count = 0;
  while(WiFi.status() != WL_CONNECTED && count < 30)
  {
    delay(1000);
    Serial.print(".");
    count++;
  }
  Serial.println();
  Serial.print("WiFi Status = ");
  Serial.println(WiFi.status());
  if(WiFi.status() == WL_CONNECTED)
  {
    Serial.println("Connected!");
    Serial.print("IP Address: ");
    Serial.println(WiFi.localIP());
  }
  else
  {
    Serial.println("Failed to connect!");
  }
  Serial.println();
  Serial.print("Dashboard: http://");
  Serial.print(WiFi.localIP());
  Serial.println("/dashboard");

  udp.begin(DISCOVERY_PORT);
  Serial.println("Waiting for HELIOS-AI backend announce...");

  server.on("/dashboard", handleDashboard);
  server.on("/admin", handleAdmin);
  server.on("/resetScore", handleResetScore);
  server.on("/resetViolations", handleResetViolations);
  server.on("/clearHistory", handleClearHistory);
  server.begin();
}

void loop()
{
  server.handleClient();
  checkDiscovery();
  if(ArduinoSerial.available())
  {
    String msg = ArduinoSerial.readStringUntil('\n');
    msg.trim();
    if(msg == lastState) return;
    if(msg == "SAFE")
    {
      lastState = "SAFE";
      saveData();
    }
    else if(msg == "HELMET")
    {
      lastState = "HELMET";
      helmetViolations++;
      safetyScore = max(0, safetyScore - 10);
      addHistory("HELMET NOT WORN");
      sendViolationToBackend("HELMET", safetyScore);
    }
    else if(msg == "ALCOHOL")
    {
      lastState = "ALCOHOL";
      alcoholViolations++;
      safetyScore = max(0, safetyScore - 25);
      addHistory("ALCOHOL DETECTED");
      sendViolationToBackend("ALCOHOL", safetyScore);
    }
  }
}
