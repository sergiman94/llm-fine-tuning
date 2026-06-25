"""
Generate synthetic customer support Q&A training data for CloudDash.

CloudDash is a fictional SaaS cloud monitoring dashboard. This script
produces ~200 chat-format conversations covering product features,
troubleshooting, pricing, and setup guidance.
"""

import json
import random
from pathlib import Path

# ---------------------------------------------------------------------------
# Knowledge base: each category maps to a list of (question, answer) pairs
# ---------------------------------------------------------------------------

FEATURES_QA = [
    (
        "What is CloudDash?",
        "CloudDash is a cloud monitoring dashboard that gives you real-time visibility into your infrastructure. It aggregates metrics from AWS, GCP, and Azure into a single pane of glass, letting you track CPU, memory, disk, network, and custom application metrics with beautiful, interactive charts."
    ),
    (
        "What kind of metrics can I monitor with CloudDash?",
        "CloudDash supports a wide range of metrics including CPU utilization, memory usage, disk I/O, network throughput, HTTP request latency, error rates, and custom application metrics. You can also create composite metrics by combining multiple data sources with our formula editor."
    ),
    (
        "Does CloudDash support custom dashboards?",
        "Yes! CloudDash lets you create fully customizable dashboards with drag-and-drop widgets. You can add line charts, bar charts, gauges, tables, and text panels. Each dashboard can be shared with your team or kept private, and you can set any dashboard as your default landing page."
    ),
    (
        "Can I set up alerts in CloudDash?",
        "Absolutely. CloudDash has a powerful alerting system. You can set threshold-based alerts (e.g., CPU > 90% for 5 minutes), anomaly detection alerts that use machine learning to spot unusual patterns, and composite alerts that combine multiple conditions. Alerts can be sent via email, Slack, PagerDuty, or webhook."
    ),
    (
        "What integrations does CloudDash support?",
        "CloudDash integrates with all major cloud providers (AWS, GCP, Azure), container platforms (Kubernetes, Docker), CI/CD tools (GitHub Actions, Jenkins, CircleCI), incident management (PagerDuty, Opsgenie), communication (Slack, Microsoft Teams), and databases (PostgreSQL, MySQL, MongoDB, Redis)."
    ),
    (
        "Does CloudDash have an API?",
        "Yes, CloudDash provides a full REST API that lets you programmatically manage dashboards, query metrics, configure alerts, and manage users. We also offer official SDKs for Python, JavaScript, Go, and Java. API documentation is available at docs.clouddash.io/api."
    ),
    (
        "Can I monitor Kubernetes clusters with CloudDash?",
        "Yes, CloudDash has first-class Kubernetes support. Install our lightweight agent via Helm chart and you'll get automatic discovery of pods, services, deployments, and nodes. You'll see metrics like pod CPU/memory, restart counts, deployment rollout status, and cluster resource utilization out of the box."
    ),
    (
        "What is CloudDash's data retention policy?",
        "Data retention depends on your plan. The Free tier retains data for 7 days, Pro retains for 30 days, and Enterprise offers up to 13 months of retention. High-resolution data (1-second intervals) is kept for 48 hours, then automatically rolled up to 1-minute and 1-hour aggregates for long-term storage."
    ),
    (
        "Does CloudDash support team collaboration?",
        "Yes! You can invite team members to your CloudDash workspace with role-based access control. Roles include Viewer (read-only), Editor (can modify dashboards), and Admin (full control). You can also create teams, share dashboards, and add annotations to charts for incident tracking."
    ),
    (
        "Can I create SLO tracking in CloudDash?",
        "CloudDash has built-in SLO (Service Level Objective) tracking. Define your SLOs with target percentages and time windows, and CloudDash will automatically calculate your error budget, burn rate, and remaining budget. You'll get alerts when your error budget is running low."
    ),
    (
        "Does CloudDash support log monitoring?",
        "CloudDash offers integrated log monitoring on the Pro and Enterprise plans. You can ingest logs from your applications and infrastructure, search them with a powerful query language, create log-based metrics, and correlate logs with your infrastructure metrics on the same dashboard."
    ),
    (
        "How does anomaly detection work in CloudDash?",
        "CloudDash's anomaly detection uses machine learning models trained on your historical metric data. It automatically learns seasonal patterns (daily, weekly) and trend baselines. When a metric deviates significantly from its expected range, an anomaly alert fires. You can tune sensitivity from low to high."
    ),
    (
        "Can I export data from CloudDash?",
        "Yes, you can export data in several ways. Individual charts can be exported as CSV or PNG. You can also use the API to programmatically export metric data in JSON format. Enterprise customers get access to scheduled reports that are emailed as PDF on a daily or weekly basis."
    ),
    (
        "Does CloudDash have a mobile app?",
        "Yes, CloudDash has mobile apps for both iOS and Android. The mobile app lets you view dashboards, receive push notification alerts, acknowledge incidents, and check metric values on the go. You can also configure which alerts should trigger push notifications."
    ),
    (
        "What is the CloudDash Agent?",
        "The CloudDash Agent is a lightweight daemon that runs on your hosts to collect and forward metrics. It uses less than 1% CPU and 50MB of memory. The agent auto-discovers common services (nginx, PostgreSQL, Redis, etc.) and starts collecting metrics immediately. It's available for Linux, macOS, and Windows."
    ),
    (
        "Can I create status pages with CloudDash?",
        "Yes, CloudDash includes a public status page feature on Pro and Enterprise plans. You can create a branded status page that shows the real-time health of your services. Subscribers get notified of incidents and maintenance windows. You can link it to your custom domain."
    ),
    (
        "Does CloudDash support dark mode?",
        "Yes, CloudDash supports both light and dark themes. You can switch between them in Settings > Appearance, or set it to follow your system preference. Dashboard screenshots and PDF exports will use the theme that was active when they were generated."
    ),
    (
        "How does CloudDash handle metric tagging?",
        "CloudDash uses a flexible tagging system. Every metric can have multiple key-value tags (e.g., env:production, service:api, region:us-east-1). You can filter, group, and aggregate metrics by tags in your queries and dashboards. Tags are automatically inherited from cloud provider metadata."
    ),
    (
        "Can I set up on-call rotations in CloudDash?",
        "CloudDash includes basic on-call scheduling on the Enterprise plan. You can create rotation schedules, define escalation policies, and route alerts to the on-call engineer. For more advanced on-call management, we recommend using our PagerDuty or Opsgenie integration."
    ),
    (
        "What browsers does CloudDash support?",
        "CloudDash supports the latest versions of Chrome, Firefox, Safari, and Edge. We recommend Chrome for the best experience. The dashboard is fully responsive and works on tablets, though we recommend the mobile app for phone-sized screens."
    ),
]

TROUBLESHOOTING_QA = [
    (
        "I can't log into CloudDash. What should I do?",
        "Here are some steps to troubleshoot login issues:\n1. Make sure you're using the correct email address associated with your account.\n2. Try resetting your password using the 'Forgot Password' link on the login page.\n3. Clear your browser cache and cookies, then try again.\n4. If you use SSO, make sure your identity provider is configured correctly.\n5. Check if your account might be locked due to too many failed attempts -- wait 15 minutes and try again.\nIf none of these work, contact support@clouddash.io with your account email."
    ),
    (
        "My alerts are not firing even though metrics exceed the threshold.",
        "There are several reasons alerts might not fire:\n1. Check that the alert is enabled (Alerts > click the alert > verify the toggle is on).\n2. Verify the evaluation window -- an alert set to 'CPU > 90% for 5 minutes' requires the condition to be true for the full 5 minutes.\n3. Make sure the notification channel is configured and verified (check Alerts > Notification Channels).\n4. Check if the alert is in a muted/silenced state (Alerts > Silences).\n5. Verify the metric query returns data by testing it in the Explore page.\nIf the issue persists, check the Alert History tab for any error messages."
    ),
    (
        "My dashboard is loading very slowly.",
        "Slow dashboard loading usually has a few causes:\n1. Reduce the time range -- querying 30 days of high-resolution data is heavier than 24 hours.\n2. Reduce the number of widgets -- try splitting into multiple dashboards if you have more than 20 widgets.\n3. Use aggregated queries (avg, sum) instead of raw data points.\n4. Check if any widget uses a very expensive query with too many group-by dimensions.\n5. Enable dashboard caching in Settings > Performance (caches data for 60 seconds).\n6. Make sure your browser is up to date and has enough available memory."
    ),
    (
        "The CloudDash Agent is not sending metrics.",
        "To troubleshoot agent connectivity:\n1. Check that the agent is running: run `sudo systemctl status clouddash-agent` on Linux.\n2. Verify your API key is correct in `/etc/clouddash/agent.yaml`.\n3. Make sure the host can reach `ingest.clouddash.io` on port 443 -- test with `curl -v https://ingest.clouddash.io/health`.\n4. Check the agent logs at `/var/log/clouddash/agent.log` for error messages.\n5. Restart the agent: `sudo systemctl restart clouddash-agent`.\n6. If behind a proxy, configure the `proxy_url` setting in the agent config."
    ),
    (
        "I'm seeing 'No Data' on my dashboard widgets.",
        "The 'No Data' message means the metric query returned no results. Here's what to check:\n1. Verify the metric name is correct -- go to Explore and search for the metric.\n2. Check the time range picker -- the data might exist in a different time window.\n3. Verify your tag filters -- a filter like `env:staging` will exclude production data.\n4. Make sure the data source is configured and healthy (Settings > Data Sources).\n5. If this is a new metric, it might take up to 60 seconds to appear after the first data point.\n6. Check that the agent or integration sending this metric is active."
    ),
    (
        "How do I fix 'API rate limit exceeded' errors?",
        "CloudDash enforces API rate limits to ensure fair usage:\n- Free tier: 100 requests/minute\n- Pro tier: 1,000 requests/minute\n- Enterprise: 10,000 requests/minute\n\nTo resolve the error:\n1. Add retry logic with exponential backoff to your API calls.\n2. Use batch endpoints where available (e.g., submit multiple metrics in one call).\n3. Cache API responses on your side when possible.\n4. If you consistently hit limits, consider upgrading your plan.\n5. Check the `X-RateLimit-Remaining` header to monitor your usage."
    ),
    (
        "My Slack notifications from CloudDash aren't working.",
        "To fix Slack notification issues:\n1. Go to Alerts > Notification Channels > Slack and verify the channel is configured.\n2. Click 'Test' to send a test notification.\n3. Make sure the CloudDash Slack app is still installed in your workspace (check Slack > Apps).\n4. Verify the target Slack channel exists and the CloudDash bot is a member of it.\n5. If you recently changed Slack workspaces, you'll need to reconnect the integration.\n6. Check if Slack is having an outage at status.slack.com."
    ),
    (
        "CloudDash is showing incorrect metric values.",
        "If metric values look wrong:\n1. Check the unit configuration on the widget -- mixing bytes and kilobytes will show unexpected numbers.\n2. Verify the aggregation function -- `avg` vs `sum` vs `max` can produce very different results.\n3. Check if the time zone setting is correct (Settings > Preferences > Time Zone).\n4. If using a formula, double-check the arithmetic in the formula editor.\n5. Compare values with the raw data in the Explore view.\n6. Make sure the agent version is up to date -- older versions had bugs with certain metric types."
    ),
    (
        "I accidentally deleted a dashboard. Can I recover it?",
        "Yes! CloudDash keeps deleted dashboards for 30 days. To recover:\n1. Go to Dashboards > Trash (icon in the sidebar).\n2. Find your deleted dashboard in the list.\n3. Click the 'Restore' button.\n4. The dashboard will be restored with all its widgets and settings.\n\nIf more than 30 days have passed, contact support@clouddash.io -- Enterprise customers have extended backup retention and we may be able to recover it."
    ),
    (
        "The CloudDash Agent is using too much CPU.",
        "High agent CPU usage is unusual but can happen:\n1. Check how many integrations are enabled -- each adds collection overhead. Disable any you don't need.\n2. Reduce the collection interval -- the default is 15 seconds, increasing to 30 or 60 seconds cuts CPU usage significantly.\n3. Update to the latest agent version (`clouddash-agent update`).\n4. Check if a custom check script is misbehaving -- review scripts in `/etc/clouddash/checks.d/`.\n5. Set resource limits in the agent config: `max_cpu_percent: 5`.\nThe agent should normally use less than 1% CPU. If it persists, send agent logs to support."
    ),
    (
        "I can't connect my AWS account to CloudDash.",
        "To connect AWS:\n1. Make sure you created the IAM role with the correct CloudDash external ID (found in Settings > Integrations > AWS).\n2. The IAM role needs the `ReadOnlyAccess` managed policy or the specific CloudDash policy from our docs.\n3. Verify the Role ARN you entered in CloudDash matches exactly what's in AWS IAM.\n4. Check that the trust relationship allows the CloudDash AWS account to assume the role.\n5. If using AWS Organizations, ensure SCPs don't block the required permissions.\n6. Wait 2-3 minutes after creating the role -- AWS IAM changes can take time to propagate."
    ),
    (
        "Graphs on my dashboard show gaps in the data.",
        "Data gaps typically indicate periods where no metrics were received:\n1. Check if the agent or data source was down during the gap (Agent > Status page).\n2. Network issues between the agent and CloudDash ingest endpoint can cause gaps.\n3. If gaps are exactly 1 hour long, check for DST or time zone issues.\n4. For cloud integrations, API throttling can cause intermittent data loss -- CloudDash retries, but prolonged throttling causes gaps.\n5. You can enable gap-filling interpolation on individual widgets (Widget Settings > Display > Fill Gaps)."
    ),
    (
        "How do I reset my CloudDash API key?",
        "To reset your API key:\n1. Log into CloudDash and go to Settings > API Keys.\n2. Find the key you want to reset and click 'Regenerate'.\n3. Copy the new key immediately -- it won't be shown again.\n4. Update the key in all places that use it (agents, scripts, CI/CD).\n\nImportant: The old key is invalidated immediately when you regenerate. Plan your update to minimize downtime. You can also create a second key before revoking the first for zero-downtime rotation."
    ),
    (
        "CloudDash is not discovering my Kubernetes pods.",
        "For Kubernetes auto-discovery:\n1. Verify the CloudDash agent was installed via the official Helm chart: `helm list -n clouddash`.\n2. Check that the agent has the required RBAC permissions -- it needs `get`, `list`, `watch` on pods, services, and deployments.\n3. Ensure the agent pod is running: `kubectl get pods -n clouddash`.\n4. Check agent logs: `kubectl logs -n clouddash -l app=clouddash-agent`.\n5. Verify the cluster API key in the agent config matches your CloudDash account.\n6. Auto-discovery can take up to 2 minutes after agent startup."
    ),
    (
        "My scheduled reports aren't being sent.",
        "To fix scheduled report issues:\n1. Go to Dashboards > Scheduled Reports and verify the schedule is enabled.\n2. Check the recipient email addresses are correct.\n3. Make sure the report sender (reports@clouddash.io) isn't being caught by your spam filter.\n4. Verify that the dashboard the report is based on still exists.\n5. Check your plan -- scheduled reports are only available on Enterprise.\n6. If the dashboard has access restrictions, the report generator needs permission to view it."
    ),
]

PRICING_QA = [
    (
        "What are CloudDash's pricing plans?",
        "CloudDash offers three plans:\n\n**Free Tier**: $0/month\n- Up to 5 hosts\n- 100 custom metrics\n- 7-day data retention\n- 5 dashboards\n- Email alerts only\n- Community support\n\n**Pro**: $15/host/month\n- Unlimited custom metrics\n- 30-day data retention\n- Unlimited dashboards\n- All notification channels\n- Log monitoring\n- Status pages\n- Email + chat support\n\n**Enterprise**: Custom pricing\n- Everything in Pro\n- 13-month data retention\n- SSO/SAML\n- On-call scheduling\n- Audit logs\n- Dedicated support engineer\n- SLA guarantee"
    ),
    (
        "Is there a free trial for CloudDash Pro?",
        "Yes! CloudDash offers a 14-day free trial of the Pro plan with full functionality. No credit card required to start. You can monitor up to 20 hosts during the trial. At the end of the trial, you can choose to subscribe to Pro or your account will automatically switch to the Free tier without losing any configuration."
    ),
    (
        "How does CloudDash billing work?",
        "CloudDash bills based on the number of hosts you monitor:\n- You're charged per host per month on the Pro plan ($15/host/month).\n- Billing is calculated based on the peak number of unique hosts reporting in each month.\n- You can pay monthly or annually (annual billing saves 20%).\n- Custom metrics beyond what's included are billed at $5 per 1,000 metrics/month.\n- Payment is accepted via credit card or invoice (Enterprise only)."
    ),
    (
        "What counts as a 'host' in CloudDash pricing?",
        "A host is any machine, VM, or container host running the CloudDash Agent. Specifically:\n- Each physical server = 1 host\n- Each VM (EC2 instance, GCE VM, etc.) = 1 host\n- Each Kubernetes node = 1 host (individual pods are not counted as hosts)\n- Serverless functions (Lambda, Cloud Functions) are billed separately at $2 per million invocations monitored.\nHosts that stop reporting for more than 2 hours are automatically removed from your count."
    ),
    (
        "Can I change my CloudDash plan at any time?",
        "Yes, you can upgrade or downgrade at any time:\n- **Upgrading**: Takes effect immediately. You'll be charged a prorated amount for the remainder of the billing cycle.\n- **Downgrading**: Takes effect at the start of your next billing cycle. You'll retain Pro/Enterprise features until then.\n- Go to Settings > Billing > Change Plan to switch.\n- If downgrading would exceed Free tier limits (e.g., more than 5 hosts), you'll need to remove hosts first."
    ),
    (
        "Does CloudDash offer discounts for startups?",
        "Yes! CloudDash has a startup program that offers:\n- 50% off Pro plan for the first year\n- Free onboarding session with our solutions team\n- Priority access to new features\n\nTo qualify, your company must be less than 3 years old, have fewer than 50 employees, and have raised less than $10M in funding. Apply at clouddash.io/startups."
    ),
    (
        "What happens if I exceed my plan limits?",
        "Here's how overages work:\n- **Free tier**: If you try to add more than 5 hosts, you'll see a prompt to upgrade. Existing hosts continue to work.\n- **Custom metrics overage**: If you exceed your included metrics, additional metrics are billed at $5 per 1,000 metrics/month. You'll get a notification at 80% and 100% usage.\n- **API rate limits**: Requests beyond your limit return a 429 error. No additional charges.\n- You'll never be surprised by a bill -- CloudDash sends usage alerts before you hit limits."
    ),
    (
        "Is there a discount for annual billing?",
        "Yes, annual billing saves you 20% compared to monthly billing. For example, Pro at $15/host/month becomes $12/host/month when billed annually ($144/host/year instead of $180/host/year). Annual plans are paid upfront for the year. Contact sales@clouddash.io for Enterprise annual pricing."
    ),
    (
        "Do I need a credit card for the free tier?",
        "No, the CloudDash Free tier does not require a credit card. Just sign up with your email, verify your account, and you can start monitoring up to 5 hosts immediately. You'll only need to provide payment information if you decide to upgrade to Pro."
    ),
    (
        "Can I get a refund from CloudDash?",
        "CloudDash offers a 30-day money-back guarantee for new Pro subscriptions. If you're not satisfied within the first 30 days, contact billing@clouddash.io for a full refund. After 30 days, we offer prorated refunds for annual plans if you cancel mid-year. Monthly plans are not refunded but you retain access until the end of your billing cycle."
    ),
]

SETUP_QA = [
    (
        "How do I get started with CloudDash?",
        "Getting started with CloudDash is straightforward:\n1. Sign up at clouddash.io -- no credit card needed for the free tier.\n2. Create your first workspace and grab your API key from Settings > API Keys.\n3. Install the CloudDash Agent on your first host (see install instructions below).\n4. Wait 30-60 seconds for metrics to appear.\n5. Create your first dashboard or use one of our pre-built templates.\n\nWe also have a guided onboarding wizard that walks you through the entire process."
    ),
    (
        "How do I install the CloudDash Agent?",
        "Install the CloudDash Agent with a single command:\n\n**Linux (Debian/Ubuntu)**:\n```\ncurl -sL https://install.clouddash.io | sudo bash -s -- --api-key YOUR_API_KEY\n```\n\n**Linux (RHEL/CentOS)**:\n```\ncurl -sL https://install.clouddash.io | sudo bash -s -- --api-key YOUR_API_KEY\n```\n\n**macOS**:\n```\nbrew install clouddash/tap/clouddash-agent\nclouddash-agent config set api_key YOUR_API_KEY\nbrew services start clouddash-agent\n```\n\n**Docker**:\n```\ndocker run -d --name clouddash-agent -e CD_API_KEY=YOUR_API_KEY clouddash/agent:latest\n```\n\nThe agent will auto-detect your environment and start collecting metrics immediately."
    ),
    (
        "How do I connect CloudDash to AWS?",
        "To connect your AWS account:\n1. In CloudDash, go to Settings > Integrations > AWS.\n2. Click 'Add AWS Account' -- this will give you a CloudFormation template link.\n3. Click the link to open AWS CloudFormation and launch the stack. This creates an IAM role with read-only permissions.\n4. Once the stack is created, copy the Role ARN from the Outputs tab.\n5. Paste the Role ARN back in CloudDash and click 'Verify'.\n6. Select which AWS services to monitor (EC2, RDS, ELB, Lambda, etc.).\n\nMetrics will start appearing within 5 minutes."
    ),
    (
        "How do I set up my first alert in CloudDash?",
        "To create your first alert:\n1. Go to Alerts > New Alert.\n2. Choose a metric (e.g., `system.cpu.percent`).\n3. Set the condition (e.g., 'is above 90 for 5 minutes').\n4. Add filters if needed (e.g., `env:production`).\n5. Choose a notification channel:\n   - Email is set up by default.\n   - For Slack, go to Alerts > Notification Channels > Add Slack first.\n6. Give the alert a descriptive name and optional description.\n7. Click 'Create Alert'.\n\nTip: Start with a lenient threshold and tighten it over time to avoid alert fatigue."
    ),
    (
        "How do I create a dashboard in CloudDash?",
        "To build a dashboard:\n1. Go to Dashboards > New Dashboard.\n2. Click 'Add Widget' to add your first visualization.\n3. Choose a widget type (Line Chart, Bar Chart, Gauge, Table, etc.).\n4. In the query editor, type a metric name or browse available metrics.\n5. Add filters and group-by dimensions as needed.\n6. Customize the widget title, colors, and display options.\n7. Click 'Save' on the widget, then drag to resize/reposition.\n8. Add more widgets and save the dashboard.\n\nPro tip: Use our template library (Dashboards > Templates) for pre-built dashboards covering common stacks like Kubernetes, AWS, and NGINX."
    ),
    (
        "How do I invite team members to CloudDash?",
        "To invite team members:\n1. Go to Settings > Team > Invite Members.\n2. Enter their email addresses (you can invite up to 10 at once).\n3. Assign a role:\n   - **Viewer**: Can view dashboards and metrics (read-only).\n   - **Editor**: Can create and modify dashboards and alerts.\n   - **Admin**: Full access including billing and user management.\n4. Click 'Send Invitations'.\n\nInvited users will receive an email with a link to join your workspace. The link expires after 7 days. Free tier supports up to 3 users; Pro and Enterprise have unlimited users."
    ),
    (
        "How do I set up the Kubernetes integration?",
        "To monitor Kubernetes with CloudDash:\n1. Get your API key from Settings > API Keys.\n2. Add the CloudDash Helm repository:\n   ```\n   helm repo add clouddash https://charts.clouddash.io\n   helm repo update\n   ```\n3. Install the agent:\n   ```\n   helm install clouddash-agent clouddash/agent \\\n     --set apiKey=YOUR_API_KEY \\\n     --namespace clouddash --create-namespace\n   ```\n4. The agent deploys as a DaemonSet on every node and a single cluster-level collector.\n5. Within 2 minutes, you'll see your cluster, nodes, pods, and services in CloudDash.\n6. Go to Dashboards > Templates > Kubernetes to use our pre-built K8s dashboard."
    ),
    (
        "How do I configure SSO/SAML for CloudDash?",
        "SSO setup (Enterprise plan only):\n1. Go to Settings > Security > Single Sign-On.\n2. Click 'Configure SAML'.\n3. Enter your Identity Provider (IdP) details:\n   - SSO URL (e.g., from Okta, Azure AD, or Google Workspace)\n   - IdP Issuer / Entity ID\n   - X.509 Certificate\n4. CloudDash will provide you with:\n   - ACS URL (Assertion Consumer Service)\n   - SP Entity ID\n   - SP Metadata XML\n5. Enter these in your IdP configuration.\n6. Test the connection with 'Test SAML Login'.\n7. Once verified, enable 'Require SSO' to enforce SSO for all users."
    ),
    (
        "How do I connect CloudDash to Slack?",
        "To set up Slack notifications:\n1. Go to Alerts > Notification Channels > Add Channel.\n2. Select 'Slack' as the channel type.\n3. Click 'Connect to Slack' -- you'll be redirected to Slack's OAuth page.\n4. Choose the Slack workspace and authorize the CloudDash app.\n5. Select the default Slack channel for notifications.\n6. Click 'Save' and then 'Test' to send a test message.\n\nYou can create multiple Slack channels (e.g., #ops-alerts for critical, #monitoring for warnings). When creating an alert, you can choose which Slack channel to notify."
    ),
    (
        "How do I set up custom metrics in CloudDash?",
        "You can submit custom metrics using the API or agent:\n\n**Via API**:\n```python\nimport requests\nrequests.post('https://ingest.clouddash.io/v1/metrics', \n    headers={'Authorization': 'Bearer YOUR_API_KEY'},\n    json={'metric': 'app.orders.count', 'value': 42, \n          'tags': {'env': 'production', 'service': 'checkout'}})\n```\n\n**Via Agent (StatsD)**:\nThe agent listens for StatsD on localhost:8125:\n```python\nimport statsd\nc = statsd.StatsClient('localhost', 8125, prefix='app')\nc.incr('orders.count')   # Counter\nc.gauge('queue.size', 35) # Gauge\nc.timing('api.latency', 250) # Timer in ms\n```\n\nCustom metrics appear in CloudDash within 30 seconds."
    ),
    (
        "How do I export my CloudDash configuration?",
        "CloudDash supports configuration as code:\n1. Install the CloudDash CLI: `pip install clouddash-cli`\n2. Authenticate: `clouddash login --api-key YOUR_API_KEY`\n3. Export all dashboards: `clouddash export dashboards --output ./dashboards/`\n4. Export alerts: `clouddash export alerts --output ./alerts/`\n5. Files are saved as YAML for easy version control.\n6. Import on another account: `clouddash import dashboards --input ./dashboards/`\n\nThis is great for disaster recovery, staging/production parity, and storing your monitoring config in Git."
    ),
    (
        "What are the system requirements for the CloudDash Agent?",
        "The CloudDash Agent is very lightweight:\n- **CPU**: < 1% average utilization\n- **Memory**: ~50 MB RSS\n- **Disk**: ~100 MB for installation\n- **Network**: ~10 KB/s average outbound traffic\n- **OS**: Linux (kernel 3.10+), macOS 10.15+, Windows Server 2016+\n- **Architecture**: x86_64 and ARM64\n\nThe agent runs as a system service (systemd on Linux, launchd on macOS, Windows Service). It auto-updates by default, but you can pin to a specific version if needed."
    ),
]

# Additional variety questions
GENERAL_QA = [
    (
        "Is CloudDash SOC 2 compliant?",
        "Yes, CloudDash is SOC 2 Type II certified. We undergo annual audits by an independent third-party firm. Our security practices include encryption at rest and in transit (TLS 1.3), regular penetration testing, access logging, and employee security training. You can request our SOC 2 report from your account manager or at security@clouddash.io."
    ),
    (
        "Where is CloudDash data stored?",
        "CloudDash operates in multiple regions:\n- **US**: Data is stored in AWS us-east-1 (N. Virginia) and us-west-2 (Oregon).\n- **EU**: Data is stored in AWS eu-west-1 (Ireland) for GDPR compliance.\n- **APAC**: Data is stored in AWS ap-southeast-1 (Singapore).\n\nYou choose your data region when creating your workspace. Data never leaves your chosen region. Enterprise customers can request additional regions."
    ),
    (
        "How do I contact CloudDash support?",
        "You can reach CloudDash support through:\n- **Email**: support@clouddash.io (all plans, response within 24 hours)\n- **Live Chat**: Available in the bottom-right corner of the CloudDash UI (Pro and Enterprise, response within 2 hours)\n- **Phone**: +1-888-CLOUDDASH (Enterprise only, 24/7)\n- **Community Forum**: forum.clouddash.io (all plans)\n- **Documentation**: docs.clouddash.io\n\nEnterprise customers also get a dedicated support engineer and guaranteed SLA response times."
    ),
    (
        "Can CloudDash monitor my on-premises servers?",
        "Yes! CloudDash works with both cloud and on-premises infrastructure. Install the CloudDash Agent on your on-prem servers just like any other host. The agent communicates outbound over HTTPS (port 443), so you typically don't need firewall changes. For air-gapped environments, Enterprise customers can use the CloudDash Proxy to funnel all agent traffic through a single egress point."
    ),
    (
        "Does CloudDash support multi-cloud monitoring?",
        "Absolutely. CloudDash is designed for multi-cloud environments. You can connect AWS, GCP, and Azure accounts simultaneously and view all your infrastructure in a single dashboard. Cross-cloud features include:\n- Unified tagging across providers\n- Cost comparison views\n- Cross-cloud dependency maps\n- Aggregate health dashboards\n\nThis is one of CloudDash's most popular features for companies with hybrid or multi-cloud architectures."
    ),
    (
        "What's new in CloudDash?",
        "Here are some recent additions to CloudDash:\n- **AI-powered root cause analysis**: Automatically correlates anomalies across metrics to suggest root causes.\n- **OpenTelemetry support**: Native OTLP ingest endpoint for traces and metrics.\n- **Dashboard variables**: Add dropdown variables to filter all widgets at once.\n- **Improved Kubernetes views**: New pod lifecycle timeline and resource quota dashboards.\n- **Terraform provider**: Manage CloudDash resources as code with our official Terraform provider.\n\nCheck our changelog at clouddash.io/changelog for the full list."
    ),
    (
        "How do I upgrade the CloudDash Agent?",
        "The CloudDash Agent auto-updates by default. To manually update:\n\n**Linux**:\n```\nsudo apt-get update && sudo apt-get upgrade clouddash-agent\n# or for RHEL/CentOS:\nsudo yum update clouddash-agent\n```\n\n**macOS**:\n```\nbrew upgrade clouddash/tap/clouddash-agent\n```\n\n**Docker**:\n```\ndocker pull clouddash/agent:latest\ndocker restart clouddash-agent\n```\n\nTo pin a specific version, set `auto_update: false` in the agent config and install the desired version explicitly."
    ),
    (
        "Can I use CloudDash with Terraform?",
        "Yes! CloudDash has an official Terraform provider. You can manage dashboards, alerts, and notification channels as code:\n\n```hcl\nresource \"clouddash_dashboard\" \"api_health\" {\n  title = \"API Health\"\n  widget {\n    type  = \"line_chart\"\n    query = \"avg:system.cpu.percent{service:api}\"\n  }\n}\n\nresource \"clouddash_alert\" \"high_cpu\" {\n  name      = \"High CPU\"\n  metric    = \"system.cpu.percent\"\n  threshold = 90\n  window    = \"5m\"\n  notify    = [clouddash_notification.slack.id]\n}\n```\n\nInstall with: `terraform init` after adding `clouddash/clouddash` to your required_providers."
    ),
]


def format_as_chat(question: str, answer: str) -> dict:
    """Format a Q&A pair as a chat conversation."""
    return {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
    }


def add_system_prompt(conversation: dict) -> dict:
    """Optionally prepend a system message to set the assistant persona."""
    system_msg = {
        "role": "system",
        "content": (
            "You are CloudDash Support Assistant, a helpful and knowledgeable "
            "customer support agent for CloudDash, a cloud monitoring dashboard "
            "SaaS product. Answer questions accurately, provide step-by-step "
            "instructions when appropriate, and be friendly and professional."
        ),
    }
    conversation["messages"].insert(0, system_msg)
    return conversation


def generate_rephrasings(qa_pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Create light variations of questions to expand the dataset."""
    variations = []
    prefixes = [
        "Hey, ",
        "Hi there, ",
        "Quick question: ",
        "I was wondering, ",
        "Can you help me? ",
        "I need help. ",
    ]
    for question, answer in qa_pairs:
        # Pick a random prefix for some of the questions
        if random.random() < 0.3:
            prefix = random.choice(prefixes)
            varied_q = prefix + question[0].lower() + question[1:]
            variations.append((varied_q, answer))
    return variations


def generate_dataset(output_path: str = "data/train.jsonl", seed: int = 42) -> str:
    """Generate the full training dataset and write to JSONL.

    Returns the path to the generated file.
    """
    random.seed(seed)

    all_qa = (
        FEATURES_QA
        + TROUBLESHOOTING_QA
        + PRICING_QA
        + SETUP_QA
        + GENERAL_QA
    )

    # Add rephrased variations to reach ~200+ samples
    variations = generate_rephrasings(all_qa)
    all_qa.extend(variations)

    # Shuffle for training
    random.shuffle(all_qa)

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    conversations = []
    for question, answer in all_qa:
        conv = format_as_chat(question, answer)
        conv = add_system_prompt(conv)
        conversations.append(conv)

    with open(output_file, "w") as f:
        for conv in conversations:
            f.write(json.dumps(conv) + "\n")

    print(f"Generated {len(conversations)} training examples -> {output_file}")
    return str(output_file)


if __name__ == "__main__":
    generate_dataset()
