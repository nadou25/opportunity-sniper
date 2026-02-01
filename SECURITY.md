# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 5.x     | :white_check_mark: |
| < 5.0   | :x:                |

## Reporting a Vulnerability

Si vous découvrez une vulnérabilité de sécurité, veuillez :

1. **Ne pas** ouvrir une issue publique
2. Envoyer un email avec :
   - Description de la vulnérabilité
   - Étapes pour reproduire
   - Impact potentiel

## ⚠️ Tokens & Secrets

Ce projet utilise des tokens sensibles (Telegram Bot Token).

**NE JAMAIS** committer :
- `telegram_config.json`
- Fichiers `.env` avec des secrets
- API keys

Utilisez les variables d'environnement ou GitHub Secrets.

## Responsible Disclosure

Nous pratiquons la divulgation responsable. Merci de nous laisser le temps de corriger avant toute publication.
