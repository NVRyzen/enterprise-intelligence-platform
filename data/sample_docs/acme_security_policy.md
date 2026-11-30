# Acme Information Security Policy

Version 4.2. Owner: Office of the CISO. Applies to all Acme employees, contractors and vendors with access to Acme systems.

## Password and Authentication Requirements

All workforce accounts must use single sign-on through the corporate identity provider. Passwords must be at least 14 characters long and must not be reused across the last 12 passwords. Multi-factor authentication is mandatory for every application that supports it; hardware security keys (FIDO2) are required for administrators and for anyone with production access. Shared accounts are prohibited except for documented break-glass accounts, which are stored in the privileged access vault and rotated after every use.

## Data Classification

Acme data is classified into four levels: Public, Internal, Confidential and Restricted. Public data may be shared freely. Internal data is for employees and approved contractors only. Confidential data, such as financial forecasts and customer contracts, must be encrypted in transit and at rest and shared only with people who have a business need. Restricted data, including compensation records, credentials and personal data of employees, requires explicit approval from the data owner before any access is granted and must never be copied to personal devices.

## Device Security

Company laptops must run full-disk encryption, the endpoint detection agent and automatic operating system updates. Devices that have not checked in with the management service for 30 days are automatically quarantined. Lost or stolen devices must be reported to the security team within 24 hours so they can be remotely wiped.

## Access Reviews

Managers must review the access of their direct reports every quarter. Access to production systems is reviewed monthly by the platform security team. Accounts of departing employees are disabled within 4 hours of the termination notice.

## Reporting Security Incidents

Suspected security incidents must be reported immediately in the #security-incidents channel or by calling the security hotline. Do not attempt to investigate a suspected compromise on your own. Phishing emails should be reported using the "Report Phish" button in the mail client.

## Vendor Security

New vendors that will process Confidential or Restricted data must complete a security questionnaire and provide a current SOC 2 Type II report before contract signature. Vendor access is reviewed annually.
