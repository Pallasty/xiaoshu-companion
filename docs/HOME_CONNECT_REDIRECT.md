# Home Connect 回调地址核对（授权暂停时仅排查）

[HA 官方说明](https://www.home-assistant.io/integrations/home_connect/) 使用 Authorization Code Grant Flow。启用 My Home Assistant 的默认配置中，三个位置不可互换：

1. Home Connect 开发者门户 **Redirect URI**：`https://my.home-assistant.io/redirect/oauth`。不要只填域名，也不要手工追加 `/`。普通 GET 的 301 规范化不等于 OAuth 注册值。
2. [My Home Assistant](https://my.home-assistant.io/) 保存的是浏览器能打开的 **HA 实例根地址**（包括协议和端口），不是回调 URL。设置应使用发起授权的同一个浏览器配置；不要在公开渠道分享个人实例地址。
3. 只有手动禁用 My Home Assistant 时才使用 `<HA 实例根地址>/auth/external/callback`，必须与 HA 实际请求一致。不要为了回避注册问题擅自修改 HA 或开放外网访问。

保存后重开开发者应用编辑框，核对完整 URI。若编辑框也只剩域名，停在门户排查阶段，确认字段和授权流程，必要时向对应地区的开发者支持报告。若完整但详情仅显示域名，不能单凭摘要认定保存失败。修改配置后按文档等待约 15 分钟，退出开发者门户登录；在明确恢复授权后，从 HA 内发起登录。浏览器本地只核对请求中解码后的 `redirect_uri`，不要分享带 code、state 或客户端 ID 的完整地址。纯手动访问回调页缺失 OAuth 上下文，不能用于验证授权成功。

此操作不修改登录凭据、HA 认证代码或设备控制权限。仅当 HA 返回已授权并出现对应实体后才讨论新的只读白名单。
